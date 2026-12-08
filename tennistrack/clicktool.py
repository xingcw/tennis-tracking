"""Interactive court keypoint clicking (needs a desktop OpenCV build: pip install opencv-python)."""
from __future__ import annotations

import json

import cv2
import numpy as np

from .court import CLICK_ORDER, KEYPOINTS


def draw_court_overlay(img, cam, color=(0, 0, 255)):
    """Project court lines + net with a calibrated camera, for a visual check."""
    from .court import court_line_segments, NET_POST_X, NET_POST_HEIGHT, NET_CENTER_HEIGHT
    out = img.copy()
    for (x0, y0), (x1, y1), _ in court_line_segments():
        pts = np.array([[x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, 0] for s in np.linspace(0, 1, 50)])
        pts = pts[cam.depth(pts) > 0.5]
        if len(pts) > 1:
            uv = cam.project_distorted(pts)
            cv2.polylines(out, [np.round(uv).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    net = np.array([[-NET_POST_X, 0, NET_POST_HEIGHT], [0, 0, NET_CENTER_HEIGHT], [NET_POST_X, 0, NET_POST_HEIGHT]])
    cv2.polylines(out, [np.round(cam.project_distorted(net)).astype(np.int32)], False, (0, 255, 255), 2)
    for name, X in KEYPOINTS.items():
        X = np.array([X])
        if cam.depth(X)[0] > 0.5:
            u, v = cam.project_distorted(X)[0]
            cv2.circle(out, (int(u), int(v)), 4, (255, 255, 0), -1)
    return out


def click_keypoints(image_path, out_json, names=CLICK_ORDER):
    """Left click = place the requested point, s = skip (not visible), u = undo, q = done.
    A magnified inset follows the mouse for sub-pixel-ish accuracy."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    clicks: dict[str, tuple[float, float]] = {}
    state = {"i": 0, "mouse": (0, 0)}
    win = "click court keypoints (s=skip, u=undo, q=done)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(ev, x, y, flags, _):
        state["mouse"] = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN and state["i"] < len(names):
            clicks[names[state["i"]]] = (float(x), float(y))
            state["i"] += 1

    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = img.copy()
        for n, (x, y) in clicks.items():
            cv2.drawMarker(vis, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(vis, n, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        msg = f"click: {names[state['i']]}" if state["i"] < len(names) else "all done - press q"
        cv2.putText(vis, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        mx, my = state["mouse"]
        r = 20
        y0, x0 = max(my - r, 0), max(mx - r, 0)
        crop = img[y0:my + r, x0:mx + r]
        if crop.size:
            z = cv2.resize(crop, (crop.shape[1] * 6, crop.shape[0] * 6), interpolation=cv2.INTER_NEAREST)
            h, w = z.shape[:2]
            cv2.line(z, (w // 2, 0), (w // 2, h), (0, 0, 255), 1)
            cv2.line(z, (0, h // 2), (w, h // 2), (0, 0, 255), 1)
            vis[60:60 + h, vis.shape[1] - w - 10:vis.shape[1] - 10] = z
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s") and state["i"] < len(names):
            state["i"] += 1
        if k == ord("u") and state["i"] > 0:
            state["i"] -= 1
            clicks.pop(names[state["i"]], None)
    cv2.destroyAllWindows()
    h, w = img.shape[:2]
    data = {"image_size": [w, h], "points": clicks}
    with open(out_json, "w") as fh:
        json.dump(data, fh, indent=2)
    return data
