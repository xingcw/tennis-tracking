"""Compare pipeline output with synthetic ground truth.

usage: python -m tennistrack eval-synth clip.mp4 out_dir
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def main(video, out_dir, verbose=True):
    gt = json.loads(Path(video).with_suffix(".truth.json").read_text())
    rep = json.loads((Path(out_dir) / "report.json").read_text())
    frames = gt["frames"]
    t0 = frames[0]["t"]
    ft = np.array([f["t"] - t0 for f in frames])
    fuv = np.array([f["uv"] for f in frames])
    rows = list(csv.DictReader(open(Path(out_dir) / "track.csv")))
    det = {int(r["frame"]): (float(r["u"]), float(r["v"])) for r in rows if r["detected"] == "1"}
    w, h = gt["camera"]["image_size"]
    visible = [(0 <= u < w and 0 <= v < h) for u, v in fuv]
    errs = [np.hypot(*(np.array(det[i]) - fuv[i])) for i in det]
    out = {"frames": len(frames), "visible": int(np.sum(visible)), "tracked_detected": len(det),
           "track_px_err_median": float(np.median(errs)) if errs else None,
           "track_outliers_gt5px": int(np.sum(np.array(errs) > 5)) if errs else None}
    # gaps in coverage
    vis_idx = [i for i, v in enumerate(visible) if v]
    missing = [i for i in vis_idx if i not in det]
    gaps = []
    for i in missing:
        if gaps and i == gaps[-1][1] + 1:
            gaps[-1][1] = i
        else:
            gaps.append([i, i])
    out["coverage_gaps_s"] = [(round(ft[a], 3), round(ft[b], 3)) for a, b in gaps if b - a >= 4]
    # events
    ev_rows = []
    hits = [e for e in gt["events"] if e["type"] == "hit"]
    bounces = [e for e in gt["events"] if e["type"] == "bounce"]
    shots = rep["shots"]
    for hgt in hits:
        th = hgt["t"] - t0
        cand = [s for s in shots if abs(s["t_start"] - th) < 0.05]
        if cand:
            s = cand[0]
            ev_rows.append(("hit", round(th, 3), round(s["t_start"] - th, 4), round(hgt["speed_kmh"], 1),
                            round(s["speed_kmh"], 1), s.get("speed_sigma_kmh")))
        else:
            ev_rows.append(("hit", round(th, 3), "MISSED", round(hgt["speed_kmh"], 1), None, None))
    est_b = [b for s in shots for b in s["bounces"]]
    for bgt in bounces:
        tb = bgt["t"] - t0
        cand = [b for b in est_b if abs(b["t"] - tb) < 0.05]
        if cand:
            b = cand[0]
            dx, dy = b["x"] - bgt["xyz"][0], b["y"] - bgt["xyz"][1]
            ev_rows.append(("bounce", round(tb, 3), f"err=({dx * 100:+.1f},{dy * 100:+.1f})cm",
                            f"gt {bgt['call']} {bgt['margin_m'] * 100:+.0f}cm",
                            f"est {b['call']} {b['margin_m'] * 100:+.0f}cm", b["half"]))
        else:
            ev_rows.append(("bounce", round(tb, 3), "MISSED", bgt["xyz"][:2], None, None))
    out["events"] = ev_rows
    out["false_events"] = len(shots) - sum(1 for r in ev_rows if r[0] == "hit" and r[2] != "MISSED")
    if verbose:
        for k, v in out.items():
            if k != "events":
                print(f"{k}: {v}")
        for r in ev_rows:
            print("  ", r)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
