"""Full synthetic check, including a realistic calibration step.

For each scenario: simulate a person clicking the visible court keypoints (1 px noise),
solve the camera *without* knowing the focal length, run the pipeline, compare with
ground truth.

usage: python tools/run_synth_suite.py SYNTH_DIR [scenario ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from anywhere without installing

from tennistrack.calibration import solve_court_pose
from tennistrack.camera import Camera
from tennistrack.court import KEYPOINTS
from tennistrack.evaluate import main as evaluate
from tennistrack.pipeline import run
from tennistrack.synth import make_clip


def simulated_clicks(cam: Camera, noise_px=1.0, seed=0):
    rng = np.random.default_rng(seed)
    w, h = cam.image_size
    pts = {}
    for name, X in KEYPOINTS.items():
        X = np.array([X])
        if cam.depth(X)[0] < 1:
            continue
        u, v = cam.project(X)[0]
        if 5 < u < w - 5 and 5 < v < h - 5:
            pts[name] = (float(u + rng.normal(0, noise_px)), float(v + rng.normal(0, noise_px)))
    return pts


def main(root, names):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in names:
        video = root / f"{name}.mp4"
        if not video.exists():
            make_clip(name, root)
        gt = json.loads(video.with_suffix(".truth.json").read_text())
        c = gt["camera"]
        true_cam = Camera(K=c["K"], rvec=c["rvec"], tvec=c["tvec"], image_size=tuple(c["image_size"]))
        clicks = simulated_clicks(true_cam)
        cam, info = solve_court_pose(clicks, true_cam.image_size)          # focal unknown
        print(f"[{name}] calibration: {info['n_points']} clicks, rms {info['reproj_rms_px']:.2f}px, "
              f"focal {cam.K[0, 0]:.0f} (true {true_cam.K[0, 0]:.0f}), "
              f"camera at {np.round(cam.center, 3)} (true {np.round(true_cam.center, 3)})")
        out = root / f"out_{name}"
        run(video, cam, out, overlay=True, log=lambda *a: None)
        summary[name] = evaluate(video, out)
    return summary


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["rally", "near_serve", "far_serve_long_return"])
