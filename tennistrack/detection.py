"""Ball candidate detection.

A detector sees a small window of frames around frame i and returns candidate ball
positions for frame i. MotionColorDetector is the classical v1; TrackNetDetector shows
the drop-in interface for a learned heat-map model (TrackNet V2/V3 take 3 frames too).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    u: float
    v: float
    area: float
    score: float          # higher = more ball-like
    radius: float = 0.0


class Detector:
    #: frames needed before/after the current one
    before: int = 1
    after: int = 1

    def detect(self, frames: list[np.ndarray], center: int) -> list[Detection]:
        """frames[center] is the current BGR frame; neighbours at center +- offsets."""
        raise NotImplementedError


class MotionColorDetector(Detector):
    """Symmetric frame differencing + yellow-green HSV + shape filtering.

    - motion: pixel changed vs frame i-gap AND vs frame i+gap (removes the "ghost" of
      the ball at its old position, static background, slow drift). Done for a short
      and a long gap and OR-ed: a far ball flying toward the camera moves < 1 px/frame
      and would cancel itself with a short gap.
    - colour: OpenCV hue 27..52 (yellow / yellow-green; skin and skin/grass edges sit below 27) with saturation / value floors,
      intersected with motion *before* blob extraction (a ball in front of a moving
      player stays a separate blob).
    - shape: area range, and for larger blobs a minimum circularity / fill ratio
      (streaks from slow shutter are allowed via `max_elongation`).
    """

    def __init__(self, gaps=(2, 12), diff_thresh: int = 10, hue=(27, 52), sat_min=50, val_min=90,
                 min_area=2, max_area=2500, max_elongation=6.0,
                 min_fill=0.35, roi_mask: np.ndarray | None = None, max_candidates=8):
        self.gaps = tuple(gaps)
        self.before = self.after = max(self.gaps)
        self.diff_thresh = diff_thresh
        self.hue, self.sat_min, self.val_min = hue, sat_min, val_min
        self.min_area, self.max_area = min_area, max_area
        self.max_elongation = max_elongation
        self.min_fill = min_fill
        self.roi_mask = roi_mask
        self.max_candidates = max_candidates
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    @staticmethod
    def _gray(f):
        return cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    def color_mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo = np.array([self.hue[0], self.sat_min, self.val_min], np.uint8)
        hi = np.array([self.hue[1], 255, 255], np.uint8)
        return cv2.inRange(hsv, lo, hi)

    def detect(self, frames, center):
        cur = frames[center]
        g1 = self._gray(cur)
        d = None
        for gp in self.gaps:   # short gap: fast balls; long gap: slow far balls (no self-overlap)
            g0 = self._gray(frames[center - gp])
            g2 = self._gray(frames[center + gp])
            dg = cv2.min(cv2.absdiff(g1, g0), cv2.absdiff(g1, g2))
            d = dg if d is None else cv2.max(d, dg)
        motion = (d > self.diff_thresh).astype(np.uint8) * 255
        if self.roi_mask is not None:
            motion &= self.roi_mask
        # colour is applied before connected components so that a ball passing in front
        # of a moving player does not merge into the player's motion blob
        color = self.color_mask(cur)
        mask = cv2.morphologyEx(motion & color, cv2.MORPH_CLOSE, self._kernel)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area or area > self.max_area:
                continue
            if area >= 25:
                elong = max(w, h) / max(min(w, h), 1)
                fill = area / float(w * h)
                if elong > self.max_elongation or fill < self.min_fill:
                    continue
            blob = labels[y:y + h, x:x + w] == i
            wts = blob * d[y:y + h, x:x + w].astype(np.float64)
            if wts.sum() <= 0:
                wts = blob.astype(np.float64)
            yy, xx = np.mgrid[y:y + h, x:x + w]
            u = float((wts * xx).sum() / wts.sum())
            v = float((wts * yy).sum() / wts.sum())
            # how much of the moving region around the blob is ball-coloured
            pad = 2
            y0, y1 = max(y - pad, 0), min(y + h + pad, cur.shape[0])
            x0, x1 = max(x - pad, 0), min(x + w + pad, cur.shape[1])
            mov = motion[y0:y1, x0:x1] > 0
            color_frac = float(area) / max(mov.sum(), 1)
            motion_strength = float(d[y:y + h, x:x + w][blob].mean()) / 255.0
            hsv = cv2.cvtColor(cur[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)[blob]
            sat = float(hsv[:, 1].mean()) / 255.0
            out.append(Detection(u, v, float(area), min(color_frac, 1.0) * (0.5 + motion_strength) * (0.5 + sat),
                                 radius=float(np.sqrt(area / np.pi))))
        out.sort(key=lambda dd: -dd.score)
        return out[: self.max_candidates]


class TrackNetDetector(Detector):
    """Adapter for a TrackNet-style heat-map model exported to ONNX.

    Expected model: input (1, 9, H, W) float32 = 3 consecutive RGB frames scaled to [0,1]
    (TrackNetV2 uses H,W = 288,512), output (1, 1 or 3, H, W) heat-map (sigmoid). Only
    the post-processing is model-agnostic; adjust `_preprocess` to your weights.
    """

    before = 1
    after = 1

    def __init__(self, onnx_path: str, input_hw=(288, 512), thresh=0.5):
        import onnxruntime as ort  # optional dependency
        self.sess = ort.InferenceSession(onnx_path, providers=ort.get_available_providers())
        self.input_name = self.sess.get_inputs()[0].name
        self.hw = input_hw
        self.thresh = thresh

    def _preprocess(self, frames):
        H, W = self.hw
        chans = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H)).transpose(2, 0, 1) for f in frames]
        return (np.concatenate(chans, 0)[None] / 255.0).astype(np.float32)

    def detect(self, frames, center):
        win = frames[center - 1: center + 2]
        heat = self.sess.run(None, {self.input_name: self._preprocess(win)})[0][0]
        heat = heat[-1] if heat.ndim == 3 else heat
        return heatmap_to_detections(heat, frames[center].shape[:2], self.thresh)


def heatmap_to_detections(heat, frame_hw, thresh=0.5, max_candidates=5):
    H, W = heat.shape
    sy, sx = frame_hw[0] / H, frame_hw[1] / W
    m = (heat > thresh).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        blob = labels == i
        wts = heat * blob
        yy, xx = np.nonzero(blob)
        u = float((wts[yy, xx] * xx).sum() / wts[yy, xx].sum())
        v = float((wts[yy, xx] * yy).sum() / wts[yy, xx].sum())
        out.append(Detection((u + 0.5) * sx - 0.5, (v + 0.5) * sy - 0.5, float(stats[i, 4] * sx * sy),
                             float(heat[blob].max())))
    out.sort(key=lambda d: -d.score)
    return out[:max_candidates]
