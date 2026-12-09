"""Broadcast-style annotated video: comet trail on the fitted 3-D path, speed tags,
bounce rings on the court plane with IN/OUT calls, a live court inset and a rally panel.

    python -m tennistrack broadcast VIDEO --camera camera.json --report out/report.json \
        --out out/broadcast.mp4 [--start-s 15 --duration-s 30] [--side-names Left,Right]
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .camera import Camera
from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH, SINGLES_HALF_WIDTH, SERVICE_LINE

FONT_DIR = Path("/usr/share/fonts/opentype/inter")
# categorical slots 1-2 of the reference palette (validated pair) and status colours
PLAYER_RGB = {"near": (37, 125, 224), "far": (244, 114, 48)}
IN_RGB = (10, 172, 35)
OUT_RGB = (220, 60, 61)
INK = (255, 255, 255)
PANEL = (17, 17, 17)


def _font(size, weight="SemiBold"):
    for name in (f"Inter-{weight}.otf", "Inter-Regular.otf"):
        p = FONT_DIR / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


@dataclass
class Seg:
    t: np.ndarray
    xyz: np.ndarray
    speed: np.ndarray       # m/s along the path
    hitter: str | None = None


def _segments(report):
    segs = []
    for s in report["segments"]:
        t = np.array(s["path_t"])
        P = np.array(s["path_xyz"])
        v = np.gradient(P, t, axis=0)
        segs.append(Seg(t, P, np.linalg.norm(v, axis=1)))
    for sh in report["shots"]:
        for j in sh["segments"]:
            if 0 <= j < len(segs):
                segs[j].hitter = sh["hitter"]
    return segs


def _rallies(shots, gap_s=3.5):
    out, cur = [], []
    for sh in shots:
        if cur and sh["t_start"] - cur[-1]["t_start"] > gap_s:
            out.append(cur)
            cur = []
        cur.append(sh)
    if cur:
        out.append(cur)
    return out


class Inset:
    """Top-down court in a corner, oriented like the camera sees the court."""

    def __init__(self, cam: Camera, w_img, h_img, size=260):
        a = cam.project(np.array([[0, -HALF_LENGTH, 0.0]]))[0]
        b = cam.project(np.array([[0, HALF_LENGTH, 0.0]]))[0]
        d = b - a
        self.horizontal = abs(d[0]) > abs(d[1])
        self.flip = (d[0] if self.horizontal else -d[1]) < 0
        L, W = 2 * HALF_LENGTH + 3.0, 2 * DOUBLES_HALF_WIDTH + 2.0
        if self.horizontal:
            self.s = size / L
            self.w, self.h = int(L * self.s), int(W * self.s)
        else:
            self.s = size / L
            self.w, self.h = int(W * self.s), int(L * self.s)
        self.x0 = w_img - self.w - 24
        self.y0 = 24
        # which side of the court is nearer the camera in the inset (horizontal layout)
        c = cam.center
        self.near_x_down = c[0] > 0

    def map(self, x, y):
        if self.horizontal:
            u = (y if not self.flip else -y) * self.s + self.w / 2
            v = (-x if not self.near_x_down else x) * self.s + self.h / 2
        else:
            u = (x if not self.flip else -x) * self.s + self.w / 2
            v = (-y if not self.flip else y) * self.s + self.h / 2
        return self.x0 + u, self.y0 + v

    def draw(self, d: ImageDraw.ImageDraw):
        d.rounded_rectangle([self.x0 - 8, self.y0 - 8, self.x0 + self.w + 8, self.y0 + self.h + 8],
                            radius=10, fill=PANEL + (170,))
        L, D, S, SL = HALF_LENGTH, DOUBLES_HALF_WIDTH, SINGLES_HALF_WIDTH, SERVICE_LINE
        poly = [self.map(-D, -L), self.map(D, -L), self.map(D, L), self.map(-D, L)]
        d.polygon(poly, fill=(38, 74, 120, 230))
        lines = [((-D, -L), (D, -L)), ((-D, L), (D, L)), ((-D, -L), (-D, L)), ((D, -L), (D, L)),
                 ((-S, -L), (-S, L)), ((S, -L), (S, L)), ((-S, -SL), (S, -SL)), ((-S, SL), (S, SL)),
                 ((0, -SL), (0, SL))]
        for p, q in lines:
            d.line([self.map(*p), self.map(*q)], fill=(235, 235, 235, 230), width=1)
        d.line([self.map(-D - 0.9, 0), self.map(D + 0.9, 0)], fill=(250, 250, 250, 255), width=2)


def _ground_ring(cam, x, y, r, n=48):
    a = np.linspace(0, 2 * np.pi, n)
    P = np.stack([x + r * np.cos(a), y + r * np.sin(a), np.zeros(n)], 1)
    return [tuple(p) for p in cam.project_distorted(P)]


def _pill(d, xy, text, font, fill, alpha=235, pad=(10, 5), anchor="mb"):
    x, y = xy
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    if anchor == "mb":
        box = [x - w / 2, y - h, x + w / 2, y]
    elif anchor == "mt":
        box = [x - w / 2, y, x + w / 2, y + h]
    else:  # left-top
        box = [x, y, x + w, y + h]
    d.rounded_rectangle(box, radius=h / 2, fill=tuple(fill) + (alpha,))
    d.text((box[0] + pad[0] - l, box[1] + pad[1] - t), text, font=font, fill=INK + (alpha,))
    return box


def render(video, camera, report_path, out_path, start_s=0.0, duration_s=None, side_names=("Near", "Far"),
           only_plausible=True, trail_s=0.35, log=print):
    cam = Camera.load(camera) if isinstance(camera, (str, Path)) else camera
    rep = json.loads(Path(report_path).read_text())
    shots = [s for s in rep["shots"] if s.get("plausible", True) or not only_plausible]
    segs = _segments(rep)
    keep = {j for s in shots for j in s["segments"]}
    segs = [s for j, s in enumerate(segs) if j in keep]
    rallies = _rallies(shots)
    names = {"near": side_names[0], "far": side_names[1]}
    bounces = [(b, sh) for sh in shots for b in sh["bounces"]]

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(round(start_s * fps))
    f1 = n_total if duration_s is None else min(n_total, f0 + int(round(duration_s * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    ff = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps}",
         "-i", "-", "-ss", f"{start_s}", "-t", f"{(f1 - f0) / fps}", "-i", str(video),
         "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
         "-preset", "veryfast", "-c:a", "aac", "-shortest", str(out_path)], stdin=subprocess.PIPE)

    inset = Inset(cam, W, H)
    f_big, f_mid, f_small, f_tiny = _font(30, "Bold"), _font(22), _font(17, "Medium"), _font(15, "Medium")
    f_huge = _font(46, "Bold")
    # which player stands on the left of the picture: compare where the two baselines project
    ul = cam.project(np.array([[0, -HALF_LENGTH, 0.0], [0, HALF_LENGTH, 0.0]]))[:, 0]
    side_x = {"near": "left" if ul[0] < ul[1] else "right", "far": "right" if ul[0] < ul[1] else "left"}
    for fi in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break
        t = fi / fps
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        # ---- bounce rings (on the court plane, under the ball) -------------------
        for b, sh in bounces:
            age = t - b["t"]
            if 0 <= age < 1.0:
                a = int(255 * (1 - age))
                col = IN_RGB if b["call"] == "IN" else OUT_RGB
                for k, r in enumerate((0.12 + 0.6 * age, 0.12 + 0.35 * age)):
                    d.line(_ground_ring(cam, b["x"], b["y"], r) + [_ground_ring(cam, b["x"], b["y"], r)[0]],
                           fill=col + (a if k == 0 else a // 2,), width=3)
                u, v = cam.project_distorted(np.array([[b["x"], b["y"], 0.0]]))[0]
                label = "IN" if b["call"] == "IN" else f"OUT {abs(b['margin_m']) * 100:.0f} cm"
                _pill(d, (u, v - 18), label, f_mid, col, alpha=a)

        # ---- comet trail + ball on the fitted path -------------------------------
        for sg in segs:
            if not (sg.t[0] - 1e-3 <= t <= sg.t[-1] + 1e-3):
                continue
            col = PLAYER_RGB.get(sg.hitter, (230, 230, 230))
            ts = np.linspace(max(sg.t[0], t - trail_s), t, 16)
            P = np.stack([np.interp(ts, sg.t, sg.xyz[:, k]) for k in range(3)], 1)
            uv = cam.project_distorted(P)
            for k in range(len(uv) - 1):
                a = int(40 + 215 * (k + 1) / len(uv))
                wdt = int(2 + 6 * (k + 1) / len(uv))
                d.line([tuple(uv[k]), tuple(uv[k + 1])], fill=col + (a,), width=wdt)
            u, v = uv[-1]
            d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=INK + (230,), width=2)

        # ---- speed tag after each hit ---------------------------------------------
        for sh in shots:
            age = t - sh["t_start"]
            if 0 <= age < 1.4:
                side = sh["hitter"]
                a = int(255 * min(1.0, 4 * age, 4 * (1.4 - age)))
                # anchor above where the ball is now (or the hit point)
                pos = None
                for sg in segs:
                    if sg.t[0] <= t <= sg.t[-1]:
                        pos = np.array([[np.interp(t, sg.t, sg.xyz[:, k]) for k in range(3)]])
                        break
                pos = np.array([sh["hit_xyz"]]) if pos is None else pos
                u, v = cam.project_distorted(pos)[0]
                u = float(np.clip(u, 90, W - 90))
                v = float(np.clip(v - 26, 60, H))
                tag = f"{sh['speed_kmh']:.0f} km/h"
                _pill(d, (u, v), tag, f_mid, PLAYER_RGB[side], alpha=a)
                how = {"hit_inferred": "from hit sound", "hit_extrapolated": "extrapolated",
                       "first_seen": "first seen"}.get(sh["start"])
                if how:
                    d.text((u, v + 4), how, font=f_tiny, fill=INK + (int(a * 0.9),), anchor="mt",
                           stroke_width=2, stroke_fill=PANEL + (int(a * 0.7),))

        # ---- court inset with this rally's bounces --------------------------------
        inset.draw(d)
        cur = next((r for r in rallies if r[0]["t_start"] - 0.5 <= t <= r[-1]["t_start"] + 3.0), None)
        if cur:
            for sh in cur:
                for b in sh["bounces"]:
                    if b["t"] <= t:
                        x, y = inset.map(b["x"], b["y"])
                        c = PLAYER_RGB[sh["hitter"]]
                        fresh = t - b["t"] < 0.8
                        r = 6 if fresh else 4
                        d.ellipse([x - r, y - r, x + r, y + r], fill=c + (255,),
                                  outline=INK + (255 if fresh else 160,), width=2 if fresh else 1)

        # ---- rally counter (top centre) ------------------------------------------
        ri = next((i for i, r in enumerate(rallies) if r[0]["t_start"] - 0.5 <= t <= r[-1]["t_start"] + 3.0), None)
        if ri is not None:
            n_shots = sum(1 for s in rallies[ri] if s["t_start"] <= t)
            _pill(d, (W / 2, 20), f"RALLY {ri + 1}   ·   SHOT {n_shots}", f_small, PANEL, alpha=200,
                  pad=(16, 8), anchor="mt")

        # ---- one stats card per player, on that player's side of the picture -------
        for side in ("near", "far"):
            done = [s for s in shots if s["hitter"] == side and s["t_start"] <= t]
            sp = [s["speed_kmh"] for s in done if s["start"] != "first_seen"]
            bz = [b for s in done for b in s["bounces"] if b["t"] <= t]
            n_in = sum(b["call"] == "IN" for b in bz)
            last = next((s for s in reversed(done) if s["start"] != "first_seen"), None)
            active = last is not None and t - last["t_start"] < 1.4
            cw, ch = 300, 132
            cx = 24 if side_x[side] == "left" else W - cw - 24
            cy = H - ch - 24
            col = PLAYER_RGB[side]
            d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=14, fill=PANEL + (215 if active else 175,))
            d.rounded_rectangle([cx, cy, cx + cw, cy + 6], radius=3, fill=col + (255,))
            if active:
                d.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=14, outline=col + (255,), width=3)
            d.text((cx + 18, cy + 18), names[side].upper(), font=f_small, fill=INK + (230,))
            d.text((cx + cw - 18, cy + 18), f"{len(done)} shot{'' if len(done) == 1 else 's'}", font=f_tiny, fill=INK + (170,), anchor="ra")
            big = "–" if last is None else f"{last['speed_kmh']:.0f}"
            d.text((cx + 18, cy + 44), big, font=f_huge, fill=INK + (255,))
            bw = d.textlength(big, font=f_huge)
            d.text((cx + 26 + bw, cy + 68), "km/h", font=f_small, fill=INK + (190,))
            # speed bar, 0-140 km/h, with a tick at this player's best so far
            bx0, bx1, by = cx + 160, cx + cw - 18, cy + 76
            d.rounded_rectangle([bx0, by, bx1, by + 8], radius=4, fill=(255, 255, 255, 50))
            if last is not None:
                f = min(1.0, last["speed_kmh"] / 140)
                d.rounded_rectangle([bx0, by, bx0 + max(8, f * (bx1 - bx0)), by + 8], radius=4, fill=col + (255,))
            if sp:
                mxx = bx0 + min(1.0, max(sp) / 140) * (bx1 - bx0)
                d.line([mxx, by - 5, mxx, by + 13], fill=INK + (230,), width=2)
            stats = (f"avg {np.mean(sp):.0f}   ·   max {max(sp):.0f} km/h" if sp else "avg –   ·   max –")
            stats += f"   ·   in {100 * n_in / len(bz):.0f}%" if bz else ""
            d.text((cx + 18, cy + ch - 30), stats, font=f_tiny, fill=INK + (200,))

        # composite
        o = np.asarray(ov, dtype=np.float32)
        alpha = o[..., 3:4] / 255.0
        rgb = frame[..., ::-1].astype(np.float32)
        out = (rgb * (1 - alpha) + o[..., :3] * alpha).astype(np.uint8)[..., ::-1]
        ff.stdin.write(np.ascontiguousarray(out).tobytes())
    ff.stdin.close()
    ff.wait()
    cap.release()
    log(f"broadcast video -> {out_path}")
