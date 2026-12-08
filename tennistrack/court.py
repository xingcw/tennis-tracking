"""Tennis court geometry, keypoints and line calls.

World frame (metres):
    origin  = centre of the net line, on the ground
    +x      = to the right, as seen from the near (camera) baseline
    +y      = toward the far baseline (the camera sits at y < -11.885)
    +z      = up
Near half is y in [-11.885, 0]. All court dimensions are to the outside edge of lines.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HALF_LENGTH = 11.885          # net to baseline
SINGLES_HALF_WIDTH = 4.115    # 8.23 / 2
DOUBLES_HALF_WIDTH = 5.485    # 10.97 / 2
SERVICE_LINE = 6.40           # net to service line
NET_CENTER_HEIGHT = 0.914
NET_POST_HEIGHT = 1.07
NET_POST_X = 6.40             # posts 0.914 m outside doubles sideline
BALL_RADIUS = 0.0335

# Named keypoints. The user clicks whichever of these are visible.
KEYPOINTS: dict[str, tuple[float, float, float]] = {}


def _add(name, x, y, z=0.0):
    KEYPOINTS[name] = (float(x), float(y), float(z))


for side, s in (("near", -1), ("far", 1)):
    y_b = s * HALF_LENGTH
    y_s = s * SERVICE_LINE
    _add(f"{side}_baseline_doubles_left", -DOUBLES_HALF_WIDTH, y_b)
    _add(f"{side}_baseline_singles_left", -SINGLES_HALF_WIDTH, y_b)
    _add(f"{side}_baseline_center", 0.0, y_b)
    _add(f"{side}_baseline_singles_right", SINGLES_HALF_WIDTH, y_b)
    _add(f"{side}_baseline_doubles_right", DOUBLES_HALF_WIDTH, y_b)
    _add(f"{side}_service_left", -SINGLES_HALF_WIDTH, y_s)
    _add(f"{side}_service_T", 0.0, y_s)
    _add(f"{side}_service_right", SINGLES_HALF_WIDTH, y_s)
_add("net_doubles_left", -DOUBLES_HALF_WIDTH, 0.0)
_add("net_singles_left", -SINGLES_HALF_WIDTH, 0.0)
_add("net_singles_right", SINGLES_HALF_WIDTH, 0.0)
_add("net_doubles_right", DOUBLES_HALF_WIDTH, 0.0)
_add("net_top_center", 0.0, 0.0, NET_CENTER_HEIGHT)
_add("net_post_top_left", -NET_POST_X, 0.0, NET_POST_HEIGHT)
_add("net_post_top_right", NET_POST_X, 0.0, NET_POST_HEIGHT)

# Order used by the interactive click tool: near half first (always visible).
CLICK_ORDER = [
    "near_baseline_doubles_left", "near_baseline_singles_left", "near_baseline_center",
    "near_baseline_singles_right", "near_baseline_doubles_right",
    "near_service_left", "near_service_T", "near_service_right",
    "net_doubles_left", "net_singles_left", "net_singles_right", "net_doubles_right",
    "net_top_center", "net_post_top_left", "net_post_top_right",
    "far_service_left", "far_service_T", "far_service_right",
    "far_baseline_doubles_left", "far_baseline_singles_left", "far_baseline_center",
    "far_baseline_singles_right", "far_baseline_doubles_right",
]


def court_line_segments() -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """Painted lines as ((x0,y0),(x1,y1), width). Coordinates are line centre-lines."""
    L, S, D, SL = HALF_LENGTH, SINGLES_HALF_WIDTH, DOUBLES_HALF_WIDTH, SERVICE_LINE
    w = 0.05
    wb = 0.08
    segs = []
    for s in (-1, 1):
        yb = s * (L - wb / 2)
        segs.append(((-D, yb), (D, yb), wb))                       # baseline
        segs.append(((0, s * L), (0, s * (L - 0.10)), w))           # centre mark
        ys = s * (SL - w / 2)
        segs.append(((-(S - w / 2), ys), ((S - w / 2), ys), w))     # service line
        segs.append(((0, 0), (0, s * SL), w))                      # centre service line
    for x in (-(D - w / 2), (D - w / 2), -(S - w / 2), (S - w / 2)):
        segs.append(((x, -L), (x, L), w))                          # sidelines
    return segs


@dataclass
class LineCall:
    verdict: str            # "IN" / "OUT"
    margin_m: float         # >0 inside by this much, <0 outside by this much
    region: str             # e.g. "near singles court", "far deuce service box"


def _box_margin(x, y, x0, x1, y0, y1):
    return min(x - x0, x1 - x, y - y0, y1 - y)


def line_call(x: float, y: float, doubles: bool = False, serve_box: str | None = None) -> LineCall:
    """In/out for a bounce at ground position (x, y).

    serve_box: None for a rally ball; otherwise one of
    "near_deuce", "near_ad", "far_deuce", "far_ad" (box the serve must land in).
    The ball touching the line is IN; we use the ball centre vs the outer line edge,
    which is the usual approximation (contact patch ~ ball centre).
    """
    half = "near" if y < 0 else "far"
    if serve_box is not None:
        side, box = serve_box.split("_")
        s = -1 if side == "near" else 1
        y0, y1 = sorted((0.0, s * SERVICE_LINE))
        # deuce box is on the receiver's right. Receiver on the near side faces +y,
        # so their right is +x. Receiver on the far side faces -y, so their right is -x.
        right_is_pos = side == "near"
        if (box == "deuce") == right_is_pos:
            x0, x1 = 0.0, SINGLES_HALF_WIDTH
        else:
            x0, x1 = -SINGLES_HALF_WIDTH, 0.0
        m = _box_margin(x, y, x0, x1, y0, y1)
        return LineCall("IN" if m >= 0 else "OUT", float(m), f"{side} {box} service box")
    W = DOUBLES_HALF_WIDTH if doubles else SINGLES_HALF_WIDTH
    y0, y1 = (-HALF_LENGTH, 0.0) if half == "near" else (0.0, HALF_LENGTH)
    m = _box_margin(x, y, -W, W, y0, y1)
    kind = "doubles" if doubles else "singles"
    return LineCall("IN" if m >= 0 else "OUT", float(m), f"{half} {kind} court")


def keypoint_array(names) -> np.ndarray:
    return np.array([KEYPOINTS[n] for n in names], dtype=np.float64)
