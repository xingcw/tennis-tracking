"""Ball detection with the pretrained WASB tennis model (GPU), written in the
detections.json format that `python -m tennistrack run --reuse-detections` reads.

usage: python tools/wasb_detect.py VIDEO OUT_DIR [--weights PATH] [--thresh 0.5] [--batch 32]

Needs third_party/WASB-SBDT (code) and its tennis weights (wasb_tennis_best.pth.tar).
Model: HRNet, 3 consecutive RGB frames at 512x288, ImageNet normalisation, outputs one
sigmoid heat-map per input frame. We slide the window one frame at a time (step=1) and
keep the heat-map of the middle frame.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
WASB = ROOT / "third_party" / "WASB-SBDT" / "src"
sys.path.insert(0, str(WASB))
from models.hrnet import HRNet  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IN_W, IN_H = 512, 288


def load_model(weights, device="cuda"):
    cfg = yaml.safe_load((WASB / "configs" / "model" / "wasb.yaml").read_text())
    from omegaconf import OmegaConf
    model = HRNet(OmegaConf.create(cfg))
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    sd = {k.removeprefix("module."): v for k, v in ck["model_state_dict"].items()}
    model.load_state_dict(sd)
    return model.to(device).eval()


def prep(frame_bgr):
    x = cv2.resize(frame_bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1).astype(np.float16)


def blobs(hm, thresh, sx, sy, max_n=5):
    m = (hm > thresh).astype(np.uint8)
    n, labels = cv2.connectedComponents(m)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(labels == i)
        w = hm[ys, xs]
        u = float((xs * w).sum() / w.sum() + 0.5) * sx - 0.5
        v = float((ys * w).sum() / w.sum() + 0.5) * sy - 0.5
        r = float(np.sqrt(len(xs) / np.pi)) * sx
        # [u, v, area, score, radius]; score = heat-map mass, like WASB's own post-processor
        out.append([u, v, float(len(xs) * sx * sy), float(w.sum()), r])
    out.sort(key=lambda d: -d[3])
    return out[:max_n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--weights", default=str(ROOT / "third_party" / "weights" / "wasb_tennis_best.pth.tar"))
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save-heatmaps", action="store_true", help="also save max heat value per frame")
    a = ap.parse_args()

    model = load_model(a.weights)
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = W / IN_W, H / IN_H
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(prep(f))
    cap.release()
    n = len(frames)
    print(f"{n} frames {W}x{H}")
    frames = np.stack(frames)

    dets, peak = {}, {}
    t0 = time.time()
    centers = list(range(1, n - 1))
    with torch.no_grad():
        for b0 in range(0, len(centers), a.batch):
            cs = centers[b0:b0 + a.batch]
            x = np.stack([frames[c - 1:c + 2].reshape(9, IN_H, IN_W) for c in cs])
            x = torch.from_numpy(x).cuda(non_blocking=True).float()
            with torch.autocast("cuda", dtype=torch.float16):
                y = model(x)
            y = (y[0] if isinstance(y, (dict, list, tuple)) else y).float().sigmoid()[:, 1].cpu().numpy()
            for c, hm in zip(cs, y):
                dets[c] = blobs(hm, a.thresh, sx, sy)
                peak[c] = float(hm.max())
    dt = time.time() - t0
    print(f"inference {dt:.1f}s ({dt / len(centers) * 1e3:.2f} ms/frame)")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "detections.json").write_text(json.dumps(dets))
    if a.save_heatmaps:
        (out / "wasb_peak.json").write_text(json.dumps(peak))
    k = np.array([len(v) for v in dets.values()])
    print(f"frames with >=1 detection: {(k > 0).mean():.1%}, mean candidates {k.mean():.2f}")


if __name__ == "__main__":
    main()
