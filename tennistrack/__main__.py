"""Command line: python -m tennistrack <command> ..."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tennistrack", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("intrinsics", help="checkerboard intrinsics")
    p.add_argument("--images", required=True, help="glob, e.g. 'calib/*.png' (frames from the same 240fps mode)")
    p.add_argument("--pattern", default="9x6", help="inner corners, cols x rows")
    p.add_argument("--square", type=float, default=0.025, help="square size in metres")
    p.add_argument("--out", default="intrinsics.json")

    p = sub.add_parser("grab-frame", help="save one frame of a video")
    p.add_argument("video")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--out", default="frame.png")

    p = sub.add_parser("click-court", help="click court keypoints on a frame (GUI)")
    p.add_argument("image")
    p.add_argument("--out", default="clicks.json")

    p = sub.add_parser("calibrate", help="camera pose (and focal) from clicked keypoints")
    p.add_argument("--clicks", required=True)
    p.add_argument("--intrinsics", help="checkerboard intrinsics json (recommended)")
    p.add_argument("--check-image", help="frame to draw the projected court on")
    p.add_argument("--out", default="camera.json")

    p = sub.add_parser("run", help="track a clip")
    p.add_argument("video")
    p.add_argument("--camera", required=True)
    p.add_argument("--out", default="out")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="multiply timestamps (e.g. 0.125 if a 240fps clip was exported as 30fps slow-mo)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--frames", type=int)
    p.add_argument("--no-overlay", action="store_true")
    p.add_argument("--reuse-detections", action="store_true")
    p.add_argument("--workers", type=int, help="processes for the 3-D analysis (1 = serial, one pass over the clip)")

    p = sub.add_parser("broadcast", help="broadcast-style annotated video from a run's report.json")
    p.add_argument("video")
    p.add_argument("--camera", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--out", default="broadcast.mp4")
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--duration-s", type=float)
    p.add_argument("--side-names", default="Near,Far", help="names for the near (y<0) and far half players")

    p = sub.add_parser("dashboard", help="HTML session report from a run's report.json")
    p.add_argument("report")
    p.add_argument("--out", default="dashboard.html")
    p.add_argument("--side-names", default="Near,Far")
    p.add_argument("--title", default="Tennis session")
    p.add_argument("--video", help="relative URL of a broadcast video to embed (clicks on shots seek it)")
    p.add_argument("--poster")

    p = sub.add_parser("synth", help="render a synthetic test clip with ground truth")
    p.add_argument("--scenario", default="rally", help="rally | near_serve | far_serve_long_return | all")
    p.add_argument("--out", default="synth")

    p = sub.add_parser("eval-synth", help="compare a run on a synthetic clip with its ground truth")
    p.add_argument("video")
    p.add_argument("out_dir")

    a = ap.parse_args(argv)

    if a.cmd == "intrinsics":
        from .calibration import calibrate_intrinsics_checkerboard, save_intrinsics
        cols, rows = (int(x) for x in a.pattern.lower().split("x"))
        files = sorted(glob.glob(a.images))
        K, dist, rms, size = calibrate_intrinsics_checkerboard(files, (cols, rows), a.square)
        save_intrinsics(a.out, K, dist, size, rms)
        print(f"rms {rms:.3f}px  fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} -> {a.out}")
    elif a.cmd == "grab-frame":
        import cv2
        cap = cv2.VideoCapture(a.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        ok, f = cap.read()
        if not ok:
            sys.exit("could not read frame")
        cv2.imwrite(a.out, f)
        print(a.out)
    elif a.cmd == "click-court":
        from .clicktool import click_keypoints
        d = click_keypoints(a.image, a.out)
        print(f"{len(d['points'])} points -> {a.out}")
    elif a.cmd == "calibrate":
        from .calibration import load_intrinsics, solve_court_pose
        c = json.loads(Path(a.clicks).read_text())
        K = dist = None
        if a.intrinsics:
            K, dist, _ = load_intrinsics(a.intrinsics)
        cam, info = solve_court_pose(c["points"], tuple(c["image_size"]), K, dist)
        cam.save(a.out)
        print(json.dumps({k: v for k, v in info.items() if k != "per_point_px"}, indent=1))
        worst = sorted(info["per_point_px"].items(), key=lambda kv: -kv[1])[:3]
        print("largest point errors (px):", worst)
        if a.check_image:
            import cv2
            from .clicktool import draw_court_overlay
            img = cv2.imread(a.check_image)
            outp = str(Path(a.out).with_suffix(".check.png"))
            cv2.imwrite(outp, draw_court_overlay(img, cam))
            print("overlay:", outp)
    elif a.cmd == "run":
        from .pipeline import run
        run(a.video, a.camera, a.out, time_scale=a.time_scale, use_audio=not a.no_audio,
            start_frame=a.start, max_frames=a.frames, overlay=not a.no_overlay,
            reuse_detections=a.reuse_detections, workers=a.workers)
    elif a.cmd == "broadcast":
        from .broadcast import render
        render(a.video, a.camera, a.report, a.out, a.start_s, a.duration_s, tuple(a.side_names.split(",")))
    elif a.cmd == "dashboard":
        from .dashboard import build
        build(a.report, a.out, tuple(a.side_names.split(",")), a.title, a.video, a.poster)
        print(a.out)
    elif a.cmd == "synth":
        from .synth import make_clip, scenarios
        names = list(scenarios()) if a.scenario == "all" else [a.scenario]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for n in names:
            out, gt = make_clip(n, a.out)
            Path(a.out, f"{n}.camera.json").write_text(json.dumps(gt["camera"], indent=1))
            print(out)
    elif a.cmd == "eval-synth":
        from .evaluate import main as ev
        ev(a.video, a.out_dir)


if __name__ == "__main__":
    main()
