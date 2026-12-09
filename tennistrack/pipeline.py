"""End-to-end offline pipeline: video -> detections -> track -> 3-D shots -> report."""
from __future__ import annotations

import csv
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .analysis import AnalysisConfig, analyze
from .audio import load_audio, onsets
from .camera import Camera
from .detection import Detection, Detector, MotionColorDetector
from .timestamps import frame_times
from .tracking import BallTracker, TrackerConfig, moving_ball_runs, select_ball_track


def iter_frames(video_path, start_frame=0, max_frames=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i >= start_frame:
            yield i, f
        i += 1
        if max_frames is not None and i >= start_frame + max_frames:
            break
    cap.release()


def detect_video(video_path, times, detector: Detector, start_frame=0, max_frames=None, log=print):
    """Run the detector over the video with a sliding window. Returns {frame_idx: [Detection]}."""
    before, after = detector.before, detector.after
    buf: deque = deque(maxlen=before + after + 1)
    out = {}
    t0 = time.time()
    for i, f in iter_frames(video_path, start_frame, max_frames):
        buf.append((i, f))
        if len(buf) == buf.maxlen:
            ci, _ = buf[before]
            out[ci] = detector.detect([b[1] for b in buf], before)
        if i % 240 == 0 and i:
            log(f"  detect: frame {i} ({(time.time() - t0) / max(len(out), 1) * 1e3:.1f} ms/frame)")
    return out


def run(video_path, camera: Camera | str, out_dir, detector: Detector | None = None,
        time_scale: float = 1.0, use_audio: bool = True, start_frame=0, max_frames=None,
        analysis_cfg: AnalysisConfig | None = None, tracker_cfg: TrackerConfig | None = None,
        overlay: bool = True, reuse_detections: bool = False, workers: int | None = None,
        multi_ball: bool | None = None, log=print) -> dict:
    """multi_ball: track every moving ball separately (several balls in play, rolling balls)
    instead of stitching one ball trajectory. None = on for clips below 100 fps.
    Below 100 fps the tracker / analysis sample counts are rescaled to the frame rate
    unless explicit configs are given."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = Camera.load(camera) if isinstance(camera, (str, Path)) else camera
    detector = detector or MotionColorDetector()

    log("[1/5] timestamps")
    times, tinfo = frame_times(str(video_path), time_scale=time_scale)
    log(f"  {len(times)} frames, {tinfo}")

    fps = float(tinfo.get("fps") or 1.0 / np.median(np.diff(times)))
    if multi_ball is None:
        multi_ball = fps < 100
    if fps < 100:
        tracker_cfg = tracker_cfg or TrackerConfig.for_fps(fps)
        analysis_cfg = analysis_cfg or AnalysisConfig.for_fps(fps)
        log(f"  {fps:.0f} fps: tracker / analysis settings rescaled; multi-ball {multi_ball}")

    log("[2/5] detection")
    cache = out_dir / "detections.json"
    if reuse_detections and cache.exists():
        raw = json.loads(cache.read_text())
        dets = {int(k): [Detection(*d) for d in v] for k, v in raw.items()}
        log(f"  reused {cache}")
    else:
        dets = detect_video(video_path, times, detector, start_frame, max_frames, log)
        cache.write_text(json.dumps({k: [[d.u, d.v, d.area, d.score, d.radius] for d in v]
                                     for k, v in dets.items()}))

    log("[3/5] tracking")
    tr = BallTracker(tracker_cfg)
    for fi in sorted(dets):
        tr.step(fi, float(times[fi]), dets[fi])
    tracks = tr.finish()
    runs = moving_ball_runs(tracks) if multi_ball else select_ball_track(tracks)
    log(f"  {len(tracks)} confirmed tracks -> {len(runs)} ball runs")
    rows = []
    for rid, r in enumerate(runs):
        for row in r:
            rows.append((*row, rid))
    rows = np.array(rows) if rows else np.zeros((0, 7))
    if len(rows) and not multi_ball:
        rows = rows[np.argsort(rows[:, 1], kind="stable")]
    det_rows = rows[rows[:, 4] > 0] if len(rows) else rows
    uv_und = cam.undistort_px(det_rows[:, 2:4]) if len(det_rows) else np.zeros((0, 2))

    log("[4/5] audio")
    aud = None
    if use_audio:
        x = load_audio(str(video_path))
        if x is not None:
            at, _ = onsets(x)
            aud = at * time_scale
            log(f"  {len(aud)} audio onsets")

    log("[5/5] 3-D analysis")
    cand_frames = sorted(dets)
    cand = (np.array([times[i] for i in cand_frames]),
            [cam.undistort_px(np.array([[d.u, d.v] for d in dets[i]])) if dets[i] else np.zeros((0, 2))
             for i in cand_frames])
    t_an = time.time()
    if len(det_rows) < 10:
        result = {"segments": [], "events": [], "shots": []}
    elif multi_ball:
        from .parallel import analyze_runs
        result = analyze_runs(cam, det_rows[:, 1], uv_und, det_rows[:, 6].astype(int), analysis_cfg, aud,
                              candidates=cand, workers=workers, log=log)
    elif workers == 1:
        result = analyze(cam, det_rows[:, 1], uv_und, det_rows[:, 6].astype(int), analysis_cfg, aud,
                         candidates=cand, log=log)
    else:
        from .parallel import analyze_parallel
        result = analyze_parallel(cam, det_rows[:, 1], uv_und, det_rows[:, 6].astype(int), analysis_cfg, aud,
                                  candidates=cand, workers=workers, log=log)
    log(f"  3-D analysis {time.time() - t_an:.1f}s")
    result["video"] = str(video_path)
    result["timestamps"] = tinfo
    result["n_frames"] = int(len(times))
    result["audio_onsets"] = None if aud is None else aud.tolist()

    # ---- outputs ----
    with open(out_dir / "track.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "u", "v", "detected", "score", "run"])
        for r in rows:
            w.writerow([int(r[0]), f"{r[1]:.6f}", f"{r[2]:.2f}", f"{r[3]:.2f}", int(r[4]), f"{r[5]:.3f}", int(r[6])])
    (out_dir / "report.json").write_text(json.dumps(result, indent=1, default=float))
    (out_dir / "summary.txt").write_text(summary_text(result) + "\n")
    from .viz import minimap, overlay_video
    minimap(result, out_dir / "minimap.png")
    if overlay:
        overlay_video(video_path, cam, rows, result, out_dir / "overlay.mp4", times,
                      start_frame=start_frame, max_frames=max_frames)
    log(summary_text(result))
    return result


def summary_text(res: dict) -> str:
    lines = []
    shots = [s for s in res.get("shots", []) if s.get("plausible", True)]
    n_bad = len(res.get("shots", [])) - len(shots)
    if n_bad:
        lines.append(f"({n_bad} implausible shot fit(s) left out; see report.json)")
    for i, s in enumerate(shots):
        sig = s.get("speed_sigma_kmh")
        tag = "发球" if s.get("serve") else {"hit": "击球", "hit_inferred": "击球(按击球声回推)",
                                                  "hit_extrapolated": "击球(外推到底线)"}.get(s["start"], "首次看到")
        sp = f"{s['speed_kmh']:.0f} km/h" + (f" ±{sig:.0f}" if sig is not None else "")
        line = f"#{i + 1} t={s['t_start']:.3f}s {tag} {s['hitter']}方 {sp}"
        if "net_clearance_m" in s:
            line += f"  过网高 {s['net_clearance_m']:+.2f} m"
        for b in s["bounces"]:
            line += (f"\n    落点 ({b['x']:+.2f}, {b['y']:+.2f}) m  {b['call']} "
                     f"(距线 {b['margin_m'] * 100:+.0f} cm, {b['region']}, 置信度 {b['confidence']})")
        lines.append(line)
    return "\n".join(lines) if lines else "(no shots found)"
