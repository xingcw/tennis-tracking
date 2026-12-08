"""Per-frame timestamps.

iPhone slo-mo files are variable frame rate and the container's nominal fps is the
*playback* rate, so we never compute t = i / fps. Instead we read every frame's pts with
ffprobe, then optionally snap them to the capture clock (removes timescale quantisation,
keeps genuine dropped frames).
"""
from __future__ import annotations

import json
import subprocess

import numpy as np


def ffprobe_frame_times(video_path: str) -> np.ndarray:
    """Presentation time (s) of every decoded video frame, in decode-output order."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "frame=best_effort_timestamp_time,pts_time,pkt_dts_time", "-of", "json", str(video_path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    frames = json.loads(out).get("frames", [])
    ts = []
    for fr in frames:
        for key in ("best_effort_timestamp_time", "pts_time", "pkt_dts_time"):
            v = fr.get(key)
            if v not in (None, "N/A"):
                ts.append(float(v))
                break
        else:
            ts.append(np.nan)
    t = np.array(ts, float)
    if np.isnan(t).any():
        raise RuntimeError("some frames have no timestamp")
    return t - t[0]


def video_stream_info(video_path: str) -> dict:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,r_frame_rate,avg_frame_rate,time_base,nb_frames,codec_name:stream_tags=rotate",
           "-of", "json", str(video_path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def regularize(t: np.ndarray, max_rel_resid: float = 0.3) -> tuple[np.ndarray, dict]:
    """Snap timestamps to a uniform capture clock t0 + n*T with integer slot n.

    Handles quantised pts (e.g. 240 fps stored at timescale 600 -> 2/3-tick jitter) and
    dropped frames (gaps of 2T, 3T ...). If the timestamps don't fit a uniform clock,
    they are returned unchanged.
    """
    t = np.asarray(t, float)
    d = np.diff(t)
    if len(d) < 3:
        return t, {"regularized": False}
    # median over 8-frame spans averages out timescale quantisation (e.g. 2/3-tick
    # alternation at timescale 600); windows containing a drop are outliers
    span = min(8, len(t) - 1)
    T = float(np.median((t[span:] - t[:-span]) / span))
    for _ in range(3):
        n = np.round((t - t[0]) / T)
        A = np.stack([np.ones_like(n), n], 1)
        (t0, T), *_ = np.linalg.lstsq(A, t, rcond=None)
    resid = t - (t0 + n * T)
    info = {"period_s": float(T), "fps": float(1 / T), "max_resid_s": float(np.abs(resid).max()),
            "dropped_frames": int(n[-1] - (len(t) - 1)), "regularized": False}
    if np.abs(resid).max() < max_rel_resid * T and np.all(np.diff(n) >= 1):
        info["regularized"] = True
        return n * T, info
    return t, info


def frame_times(video_path: str, time_scale: float = 1.0, snap: bool = True):
    """Capture-time timestamps in seconds.

    time_scale: multiply by this (e.g. 1/8 if the file was exported with the slow-motion
    baked in at 30 fps from a 240 fps capture). The trajectory fitter's free-g self-check
    reveals a wrong scale: fitted g scales as 1/time_scale^2.
    """
    t = ffprobe_frame_times(video_path) * time_scale
    info = {}
    if snap:
        t, info = regularize(t)
    return t, info
