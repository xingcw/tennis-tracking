"""Visual outputs: top-down minimap and an annotated video."""
from __future__ import annotations

import cv2
import numpy as np

from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH, court_line_segments


def _w2m(x, y, s, ox, oy):
    # minimap: +y (far) is up, near baseline at the bottom
    return int(round(ox + x * s)), int(round(oy - y * s))


def minimap(result, path, scale=28, margin=60):
    W = int(2 * (DOUBLES_HALF_WIDTH + 2) * scale)
    H = int(2 * (HALF_LENGTH + 3) * scale)
    ox, oy = W / 2, H / 2
    img = np.full((H, W, 3), (95, 110, 60), np.uint8)
    p0 = _w2m(-DOUBLES_HALF_WIDTH, HALF_LENGTH, scale, ox, oy)
    p1 = _w2m(DOUBLES_HALF_WIDTH, -HALF_LENGTH, scale, ox, oy)
    cv2.rectangle(img, p0, p1, (150, 100, 55), -1)
    for (x0, y0), (x1, y1), lw in court_line_segments():
        cv2.line(img, _w2m(x0, y0, scale, ox, oy), _w2m(x1, y1, scale, ox, oy), (240, 240, 240), 2)
    cv2.line(img, _w2m(-6.4, 0, scale, ox, oy), _w2m(6.4, 0, scale, ox, oy), (40, 40, 40), 3)
    # far half is low confidence from a behind-baseline camera
    shade = img.copy()
    cv2.rectangle(shade, (0, 0), (W, int(oy)), (0, 0, 0), -1)
    img = cv2.addWeighted(img, 0.8, shade, 0.2, 0)
    colors = [(0, 200, 255), (255, 120, 0), (0, 255, 120), (255, 0, 200), (0, 120, 255)]
    for i, sg in enumerate(result.get("segments", [])):
        pts = np.array(sg["path_xyz"])
        poly = np.array([_w2m(x, y, scale, ox, oy) for x, y, _ in pts], np.int32)
        cv2.polylines(img, [poly], False, colors[i % len(colors)], 2, cv2.LINE_AA)
    for k, sh in enumerate(result.get("shots", [])):
        hx, hy = sh["hit_xyz"][0], sh["hit_xyz"][1]
        cv2.circle(img, _w2m(hx, hy, scale, ox, oy), 6, (255, 255, 255), 2)
        cv2.putText(img, f"{sh['speed_kmh']:.0f}", _w2m(hx + 0.3, hy, scale, ox, oy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for b in sh["bounces"]:
            c = (60, 220, 60) if b["call"] == "IN" else (40, 40, 230)
            cv2.circle(img, _w2m(b["x"], b["y"], scale, ox, oy), 7, c, -1, cv2.LINE_AA)
    cv2.putText(img, "far half (low confidence)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    cv2.imwrite(str(path), img)
    return img


def overlay_video(video_path, cam, rows, result, out_path, times, start_frame=0, max_frames=None, trail=40):
    from .pipeline import iter_frames
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    by_frame = {int(r[0]): r for r in rows}
    # 3-D fitted paths reprojected
    fitted = []
    for sg in result.get("segments", []):
        P = np.array(sg["path_xyz"])
        fitted.append((sg["t0"], sg["t1"], cam.project_distorted(P)))
    events = []
    for sh in result.get("shots", []):
        events.append((sh["t_start"], f"{'SERVE' if sh.get('serve') else 'HIT'} {sh['speed_kmh']:.0f} km/h"))
        for b in sh["bounces"]:
            events.append((b["t"], f"BOUNCE {b['call']} ({b['margin_m'] * 100:+.0f} cm)"))
    hist = []
    for i, f in iter_frames(video_path, start_frame, max_frames):
        t = times[i]
        for t0, t1, uv in fitted:
            if t0 - 0.05 <= t <= t1 + 0.3:
                cv2.polylines(f, [np.round(uv).astype(np.int32)], False, (255, 160, 0), 1, cv2.LINE_AA)
        r = by_frame.get(i)
        if r is not None:
            hist.append((int(r[2]), int(r[3]), bool(r[4])))
        hist = hist[-trail:]
        for (u, v, d) in hist:
            cv2.circle(f, (u, v), 2, (0, 0, 255) if d else (0, 165, 255), -1)
        if r is not None:
            cv2.circle(f, (int(r[2]), int(r[3])), 10, (0, 0, 255) if r[4] else (0, 165, 255), 2)
        y = 40
        for te, txt in events:
            if 0 <= t - te < 0.6:
                cv2.putText(f, txt, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
                y += 45
        cv2.putText(f, f"t={t:.3f}s", (w - 260, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        vw.write(f)
    vw.release()
