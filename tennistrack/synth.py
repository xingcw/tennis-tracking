"""Synthetic test clips: physically simulated rallies rendered through a known camera.

Rendered effects: court + lines, translucent net (far-side ball seen through it), two
moving players, motion blur (finite shutter), ball shadow, sensor noise, H.264
compression, VFR timestamps (dropped frames + timescale-600 quantisation) and an audio
track with hit / bounce sounds delayed by the speed of sound.
"""
from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import Camera, intrinsics_from_hfov
from .court import (BALL_RADIUS, DOUBLES_HALF_WIDTH, HALF_LENGTH, NET_CENTER_HEIGHT, NET_POST_HEIGHT,
                    NET_POST_X, court_line_segments, line_call)
from .physics import G, K_DEFAULT, _rk4, magnus_c

FPS = 240.0
BALL_BGR = np.array([70, 232, 212], float)


def default_camera(width=1920, height=1080, hfov=70.0, x=0.3, behind=3.0, height_m=1.6):
    K = intrinsics_from_hfov(width, height, hfov)
    eye = [x, -HALF_LENGTH - behind, height_m]
    return Camera.look_at(K, eye, [0.0, 0.0, -0.75], (width, height))


# --------------------------------------------------------------------------- physics
@dataclass
class ShotSpec:
    target_xy: tuple[float, float]
    speed: float                  # m/s at the racket
    cl: float = 0.1               # Magnus lift coefficient
    spin: str = "top"             # top / slice / flat
    hit_y: float | None = None    # take the ball when |y| exceeds this (after its bounce)
    start: tuple | None = None    # explicit start position (first shot or serve)
    hitter_z_min: float = 0.0


def _spin_c(v, cl, kind):
    if kind == "flat" or cl == 0:
        return np.zeros(3)
    horiz = np.array([v[0], v[1], 0.0])
    horiz /= np.linalg.norm(horiz)
    axis = np.cross(horiz, [0, 0, 1])     # topspin axis (ball travelling along horiz)
    if kind == "slice":
        axis = -axis
    return magnus_c(cl, axis)


def _fly_to_ground(p, v, c, dt=1 / 1000, t_max=4.0):
    """Landing point and height when crossing the net plane (y=0). Scalar RK4 (fast)."""
    k, g = K_DEFAULT, G
    cx, cy, cz = (float(a) for a in c)
    x, y, z = (float(a) for a in p)
    vx, vy, vz = (float(a) for a in v)

    def acc(vx, vy, vz):
        s = (vx * vx + vy * vy + vz * vz) ** 0.5
        return (-k * s * vx + s * (cy * vz - cz * vy),
                -k * s * vy + s * (cz * vx - cx * vz),
                -k * s * vz - g + s * (cx * vy - cy * vx))
    t = 0.0
    z_net = None
    h = dt
    while t < t_max:
        a1 = acc(vx, vy, vz)
        a2 = acc(vx + .5 * h * a1[0], vy + .5 * h * a1[1], vz + .5 * h * a1[2])
        a3 = acc(vx + .5 * h * a2[0], vy + .5 * h * a2[1], vz + .5 * h * a2[2])
        a4 = acc(vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
        nx = x + h * (vx + h / 6 * (a1[0] + a2[0] + a3[0]))
        ny = y + h * (vy + h / 6 * (a1[1] + a2[1] + a3[1]))
        nz = z + h * (vz + h / 6 * (a1[2] + a2[2] + a3[2]))
        nvx = vx + h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
        nvy = vy + h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
        nvz = vz + h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
        if z_net is None and (ny > 0) != (y > 0):
            z_net = nz
        if nz <= BALL_RADIUS and nvz < 0:
            f = (z - BALL_RADIUS) / max(z - nz, 1e-12)
            return np.array([x + f * (nx - x), y + f * (ny - y), BALL_RADIUS]), z_net
        x, y, z, vx, vy, vz = nx, ny, nz, nvx, nvy, nvz
        t += h
    return np.array([x, y, z]), z_net


def aim(p0, target_xy, speed, cl, kind, net_margin=0.3):
    """Velocity (low trajectory) that lands on target_xy and clears the net."""
    p0 = np.asarray(p0, float)
    d = np.asarray(target_xy) - p0[:2]
    az0 = np.arctan2(d[0], d[1])

    def vel(el, az):
        return speed * np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])

    best = None
    for el in np.radians(np.arange(-12, 30, 1.0)):
        v = vel(el, az0)
        q, zn = _fly_to_ground(p0, v, _spin_c(v, cl, kind))
        if zn is not None and zn < 0.95 + net_margin:
            continue
        err = abs(np.linalg.norm(q[:2] - p0[:2]) - np.linalg.norm(d))
        if best is None or err < best[0]:
            best = (err, el)
        if err < 0.3:
            break

    def res(ang):
        v = vel(*ang)
        q, _ = _fly_to_ground(p0, v, _spin_c(v, cl, kind))
        return q[:2] - np.asarray(target_xy)
    sol = least_squares(res, [best[1], az0], diff_step=1e-5, xtol=1e-12, ftol=1e-12,
                        bounds=([best[1] - np.radians(1.5), az0 - 0.3], [best[1] + np.radians(1.5), az0 + 0.3]))
    v = vel(*sol.x)
    return v, _spin_c(v, cl, kind)


@dataclass
class Truth:
    t: np.ndarray
    pos: np.ndarray
    events: list = field(default_factory=list)


def simulate(shots: list[ShotSpec], t_start=0.12, duration=3.0, dt=1 / 4800, e=0.75, mu=0.62,
             toss: dict | None = None):
    """Integrate the whole clip. Returns Truth sampled every dt (fine grid)."""
    ts, ps, events = [], [], []
    t = 0.0
    p = np.array(shots[0].start, float)
    v = np.zeros(3)
    c = np.zeros(3)
    in_flight = False
    if toss:
        p = np.array(toss["p"], float)
        v = np.array(toss["v"], float)
        in_flight = True
    shot_i = 0
    bounced_since_hit = True
    next_hit_t = t_start
    while t < duration:
        # scripted first hit at t_start, later hits when the ball crosses hit_y after a bounce
        do_hit = False
        if shot_i == 0 and t >= next_hit_t:
            do_hit = True
        elif shot_i > 0 and shot_i < len(shots) and bounced_since_hit:
            hy = shots[shot_i].hit_y
            if hy is not None and abs(p[1]) >= hy and np.sign(p[1]) == np.sign(v[1]):
                do_hit = True
        if do_hit and shot_i < len(shots):
            sp = shots[shot_i]
            if shot_i == 0 and sp.start is not None and not toss:
                p = np.array(sp.start, float)
            v, c = aim(p, sp.target_xy, sp.speed, sp.cl, sp.spin)
            events.append({"type": "hit", "t": t, "xyz": p.tolist(), "speed_kmh": float(np.linalg.norm(v) * 3.6),
                           "hitter": "near" if p[1] < 0 else "far"})
            shot_i += 1
            in_flight = True
            bounced_since_hit = False
        if in_flight:
            pn, vn = _rk4(p[None], v[None], dt, K_DEFAULT, G, c[None])
            pn, vn = pn[0], vn[0]
            if pn[2] <= BALL_RADIUS and vn[2] < 0:
                frac = (p[2] - BALL_RADIUS) / max(p[2] - pn[2], 1e-12)
                tb = t + frac * dt
                pb = p + frac * (pn - p)
                pb[2] = BALL_RADIUS
                vin = v + frac * (vn - v)
                call = line_call(pb[0], pb[1])
                events.append({"type": "bounce", "t": float(tb), "xyz": pb.tolist(),
                               "speed_before_kmh": float(np.linalg.norm(vin) * 3.6), "call": call.verdict,
                               "margin_m": call.margin_m})
                vn = np.array([vin[0] * mu, vin[1] * mu, -e * vin[2]])
                if vn[2] < 1.0:          # ball basically rolling: stop simulating it
                    in_flight = False
                    events.pop()
                pn = pb + vn * (1 - frac) * dt
                bounced_since_hit = True
            p, v = pn, vn
        ts.append(t)
        ps.append(p.copy())
        t += dt
    return Truth(np.array(ts), np.array(ps), events)


# --------------------------------------------------------------------------- rendering
def _poly(cam, pts3):
    return np.round(cam.project(np.asarray(pts3, float)) * 16).astype(np.int32)


def render_background(cam: Camera):
    w, h = cam.image_size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 70, 40)       # fence / trees
    # horizon line: everything below is ground
    ground = [(-30, cam.center[1] + 1.5, 0), (30, cam.center[1] + 1.5, 0), (30, 60, 0), (-30, 60, 0)]
    cv2.fillPoly(img, [_poly(cam, ground)], (70, 120, 75), cv2.LINE_AA, 4)
    # fence base wall at y = +20
    wall = [(-18, 20, 0), (18, 20, 0), (18, 20, 3.5), (-18, 20, 3.5)]
    cv2.fillPoly(img, [_poly(cam, wall)], (45, 80, 45), cv2.LINE_AA, 4)
    cv2.fillPoly(img, [_poly(cam, ground[:2] + [(30, 20, 0), (-30, 20, 0)])], (70, 120, 75), cv2.LINE_AA, 4)
    court = [(-DOUBLES_HALF_WIDTH - 1.5, -HALF_LENGTH - 2.0, 0), (DOUBLES_HALF_WIDTH + 1.5, -HALF_LENGTH - 2.0, 0),
             (DOUBLES_HALF_WIDTH + 1.5, HALF_LENGTH + 4, 0), (-DOUBLES_HALF_WIDTH - 1.5, HALF_LENGTH + 4, 0)]
    cv2.fillPoly(img, [_poly(cam, court)], (95, 110, 60), cv2.LINE_AA, 4)
    inner = [(-DOUBLES_HALF_WIDTH, -HALF_LENGTH, 0), (DOUBLES_HALF_WIDTH, -HALF_LENGTH, 0),
             (DOUBLES_HALF_WIDTH, HALF_LENGTH, 0), (-DOUBLES_HALF_WIDTH, HALF_LENGTH, 0)]
    cv2.fillPoly(img, [_poly(cam, inner)], (150, 100, 55), cv2.LINE_AA, 4)
    for (x0, y0), (x1, y1), lw in court_line_segments():
        d = np.array([x1 - x0, y1 - y0], float)
        d /= np.linalg.norm(d)
        nrm = np.array([-d[1], d[0]]) * lw / 2
        quad = [(x0 + nrm[0], y0 + nrm[1], 0), (x1 + nrm[0], y1 + nrm[1], 0),
                (x1 - nrm[0], y1 - nrm[1], 0), (x0 - nrm[0], y0 - nrm[1], 0)]
        cv2.fillPoly(img, [_poly(cam, quad)], (235, 238, 240), cv2.LINE_AA, 4)
    # static texture
    rng = np.random.default_rng(1)
    tex = rng.normal(0, 4, (h // 4, w // 4, 1))
    tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    img = np.clip(img + tex, 0, 255).astype(np.uint8)
    # net alpha map
    net = np.zeros((h, w), np.float32)
    top = [(-NET_POST_X, 0, NET_POST_HEIGHT), (0, 0, NET_CENTER_HEIGHT), (NET_POST_X, 0, NET_POST_HEIGHT)]
    poly = [(-NET_POST_X, 0, 0), (NET_POST_X, 0, 0), top[2], top[1], top[0]]
    cv2.fillPoly(net, [_poly(cam, poly)], 0.45, cv2.LINE_AA, 4)
    tape = np.zeros((h, w), np.float32)
    for a, b in ((top[0], top[1]), (top[1], top[2])):
        q = [a, b, (b[0], 0, b[2] - 0.06), (a[0], 0, a[2] - 0.06)]
        cv2.fillPoly(tape, [_poly(cam, q)], 1.0, cv2.LINE_AA, 4)
    for x in (-NET_POST_X, NET_POST_X):
        q = [(x - 0.04, 0, 0), (x + 0.04, 0, 0), (x + 0.04, 0, NET_POST_HEIGHT), (x - 0.04, 0, NET_POST_HEIGHT)]
        cv2.fillPoly(tape, [_poly(cam, q)], 0.9, cv2.LINE_AA, 4)
    return img, net, tape


def _blend_net(roi, net_a, tape_a):
    out = roi.astype(np.float32)
    out = out * (1 - net_a[..., None]) + np.array([30, 30, 30], np.float32) * net_a[..., None]
    out = out * (1 - tape_a[..., None]) + np.array([240, 240, 240], np.float32) * tape_a[..., None]
    return out


def _draw_player(img, cam, x, y, color_shirt=(235, 235, 235)):
    """Crude player: legs, torso, head as projected boxes/ellipses."""
    parts = [((0.0, 0.0), (0.45, 0.9), (40, 40, 50)),      # legs/shorts
             ((0.0, 0.9), (0.5, 0.65), color_shirt),        # torso
             ((0.0, 1.55), (0.22, 0.25), (120, 150, 200))]  # head (skin)
    for (dx, z0), (wd, ht), col in parts:
        q = [(x - wd / 2, y, z0), (x + wd / 2, y, z0), (x + wd / 2, y, z0 + ht), (x - wd / 2, y, z0 + ht)]
        cv2.fillPoly(img, [_poly(cam, q)], col, cv2.LINE_AA, 4)


def _ball_patch(cam, positions, img_shape, shadow_dir=np.array([0.35, 0.5, -1.0])):
    """Accumulated coverage of a moving ball over the exposure. Returns list of
    (x0, y0, coverage_ball, coverage_shadow)."""
    h, w = img_shape[:2]
    uv = cam.project(positions)
    depth = cam.depth(positions)
    r = cam.K[0, 0] * BALL_RADIUS / np.clip(depth, 0.1, None)
    # shadow: project along sun direction onto ground
    s = -positions[:, 2] / shadow_dir[2]
    sh = positions + s[:, None] * shadow_dir
    sh[:, 2] = 0.002
    uvs = cam.project(sh)
    rs = cam.K[0, 0] * BALL_RADIUS / np.clip(cam.depth(sh), 0.1, None)
    out = []
    for U, R, scale in ((uv, r, 1.0), (uvs, rs, 0.55)):
        x0 = int(np.floor(U[:, 0].min() - R.max() - 3))
        x1 = int(np.ceil(U[:, 0].max() + R.max() + 3))
        y0 = int(np.floor(U[:, 1].min() - R.max() - 3))
        y1 = int(np.ceil(U[:, 1].max() + R.max() + 3))
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h or (depth <= 0.2).any():
            out.append(None)
            continue
        x0c, y0c = max(x0, 0), max(y0, 0)
        x1c, y1c = min(x1, w), min(y1, h)
        yy, xx = np.mgrid[y0c:y1c, x0c:x1c]
        cov = np.zeros(xx.shape, np.float32)
        for (u, v), rr in zip(U, R):
            d = np.hypot(xx - u, yy - v)
            cov += np.clip(rr + 0.5 - d, 0, 1)
        cov /= len(U)
        out.append((x0c, y0c, cov * scale))
    return out


def render_clip(out_path, truth: Truth, cam: Camera, duration=None, shutter_s=1 / 1000, noise=2.5,
                drop_mod=(37, 53), players=None, audio=True, timescale=600, crf=16, seed=0):
    """Render truth to an MP4 with VFR timestamps; returns dict with ground-truth per frame."""
    out_path = Path(out_path)
    rng = np.random.default_rng(seed)
    bg, net_a, tape_a = render_background(cam)
    base_net = np.clip(_blend_net(bg, net_a, tape_a), 0, 255).astype(np.uint8)
    w, h = cam.image_size
    duration = duration or truth.t[-1]
    n_slots = int(duration * FPS)
    keep = [n for n in range(n_slots) if (n * drop_mod[0]) % drop_mod[1] != 0 or n == 0]
    noise_bank = [rng.normal(0, noise, (h, w, 3)).astype(np.float32) for _ in range(6)]

    def ball_at(tq):
        i = np.clip(np.searchsorted(truth.t, tq), 1, len(truth.t) - 1)
        a = (tq - truth.t[i - 1]) / (truth.t[i] - truth.t[i - 1])
        return truth.pos[i - 1] + a[:, None] * (truth.pos[i] - truth.pos[i - 1])

    hits = [e for e in truth.events if e["type"] == "hit"]

    def player_x(side, tq):
        # move toward the x of that side's hits, smoothly
        xs = [(e["t"], e["xyz"][0] + 0.55) for e in hits if e["hitter"] == side]
        if not xs:
            return 0.5 if side == "near" else -0.5
        ts_, xv = zip(*xs)
        return float(np.interp(tq, ts_, xv))

    frames_truth = []
    tmp_raw = out_path.with_suffix(".frames")
    tmp_raw.mkdir(exist_ok=True)
    proc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w}x{h}", "-framerate", str(int(FPS)), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                             "-g", "48", str(tmp_raw / "cfr.mp4")], stdin=subprocess.PIPE)
    sub = np.linspace(-0.5, 0.5, 7) * shutter_s
    for k, n in enumerate(keep):
        tn = n / FPS
        frame = base_net.copy()
        xf = player_x("far", tn)
        xn = player_x("near", tn)
        pos = ball_at(tn + sub)
        patches = _ball_patch(cam, pos, frame.shape)
        # far player and far ball are drawn on the un-netted background then re-netted
        need = []
        pf = _poly(cam, [(xf - 0.6, HALF_LENGTH + 1.0, 0), (xf + 0.6, HALF_LENGTH + 1.0, 1.9)]) // 16
        need.append((max(pf[:, 0].min() - 2, 0), max(pf[:, 1].min() - 2, 0), pf[:, 0].max() + 3, pf[:, 1].max() + 3))
        if pos[:, 1].mean() > 0:
            for pt in patches:
                if pt is not None:
                    x0, y0, cov = pt
                    need.append((x0, y0, x0 + cov.shape[1], y0 + cov.shape[0]))
        scene = bg.copy()
        _draw_player(scene, cam, xf, HALF_LENGTH + 1.0, (230, 230, 230))
        if pos[:, 1].mean() > 0:
            _paint_ball(scene, patches)
        for x0, y0, x1, y1 in need:
            x0, y0 = int(max(x0, 0)), int(max(y0, 0))
            x1, y1 = int(min(x1, w)), int(min(y1, h))
            if x1 > x0 and y1 > y0:
                frame[y0:y1, x0:x1] = np.clip(_blend_net(scene[y0:y1, x0:x1], net_a[y0:y1, x0:x1],
                                                         tape_a[y0:y1, x0:x1]), 0, 255)
        _draw_player(frame, cam, xn, -HALF_LENGTH - 0.6, (225, 230, 235))
        if pos[:, 1].mean() <= 0:
            _paint_ball(frame, patches)
        f32 = frame.astype(np.float32) + noise_bank[k % len(noise_bank)]
        frame = np.clip(f32, 0, 255).astype(np.uint8)
        proc.stdin.write(frame.tobytes())
        p_mid = ball_at(np.array([tn]))[0]
        frames_truth.append({"slot": n, "t": tn, "xyz": p_mid.tolist(), "uv": cam.project(p_mid).tolist()})
    proc.stdin.close()
    proc.wait()
    # re-time: frame k gets pts = keep[k]/FPS (VFR with drops), stored at the given timescale
    retimed = tmp_raw / "vfr.mp4"
    _retime(tmp_raw / "cfr.mp4", retimed, [n / FPS for n in keep], timescale)
    if audio:
        wav = tmp_raw / "audio.wav"
        write_audio(wav, truth, cam, duration)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(retimed), "-i", str(wav), "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k", "-video_track_timescale", str(timescale), "-shortest",
                        str(out_path)], check=True)
    else:
        retimed.replace(out_path)
    gt = {"camera": cam.to_dict(), "fps_capture": FPS, "shutter_s": shutter_s, "frames": frames_truth,
          "events": truth.events, "dropped_slots": n_slots - len(keep)}
    out_path.with_suffix(".truth.json").write_text(json.dumps(gt, indent=1))
    for f in tmp_raw.iterdir():
        f.unlink()
    tmp_raw.rmdir()
    return gt


def _paint_ball(img, patches):
    for idx, pt in enumerate(patches):
        if pt is None:
            continue
        x0, y0, cov = pt
        roi = img[y0:y0 + cov.shape[0], x0:x0 + cov.shape[1]].astype(np.float32)
        a = cov[..., None]
        col = BALL_BGR if idx == 0 else np.array([0, 0, 0], np.float32)
        roi = roi * (1 - a) + col * a
        img[y0:y0 + cov.shape[0], x0:x0 + cov.shape[1]] = np.clip(roi, 0, 255).astype(np.uint8)


def _retime(src, dst, times, timescale):
    """Give frame N the timestamp slot(N)/FPS (dropped slots leave gaps) via setpts."""
    # Build a piecewise expression: pts = slot(N)/FPS. slot(N) = N + number of drops before N.
    slots = np.round(np.array(times) * FPS).astype(int)
    extra = slots - np.arange(len(slots))
    # breakpoints where `extra` increases
    terms = [f"{int(extra[0])}"]
    for i in range(1, len(extra)):
        if extra[i] != extra[i - 1]:
            terms.append(f"{int(extra[i] - extra[i - 1])}*gte(N,{i})")
    expr = "+".join(terms)
    vf = f"setpts='(N+{expr})/({int(FPS)}*TB)'"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p",
                    "-video_track_timescale", str(timescale), str(dst)], check=True)


def write_audio(path, truth: Truth, cam: Camera, duration, sr=48000, seed=0):
    rng = np.random.default_rng(seed)
    n = int(duration * sr) + sr // 10
    x = rng.normal(0, 0.004, n)
    # wind-ish low-frequency rumble
    x += np.convolve(rng.normal(0, 0.02, n), np.ones(400) / 400, mode="same")
    tt = np.arange(int(0.03 * sr)) / sr
    for e in truth.events:
        d = np.linalg.norm(np.array(e["xyz"]) - cam.center)
        t_arr = e["t"] + d / 343.0
        i = int(round(t_arr * sr))
        if e["type"] == "hit":
            s = 0.5 * np.exp(-tt / 0.004) * (np.sin(2 * np.pi * 1500 * tt) + 0.6 * np.sin(2 * np.pi * 3100 * tt))
        else:
            s = 0.12 * np.exp(-tt / 0.003) * np.sin(2 * np.pi * 1000 * tt)
        s *= 8.0 / max(d, 4.0)
        j = min(n, i + len(s))
        if 0 <= i < n:
            x[i:j] += s[: j - i]
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((x * 32767).astype(np.int16).tobytes())


# --------------------------------------------------------------------------- scenarios
def scenarios():
    L = HALF_LENGTH
    return {
        "rally": dict(
            shots=[ShotSpec((1.2, -8.3), 30.0, 0.12, "top", start=(-1.5, L + 0.4, 0.95)),
                   ShotSpec((-2.0, 7.5), 32.0, 0.10, "top", hit_y=L + 0.3),
                   ShotSpec((-3.2, -10.6), 27.0, 0.08, "slice", hit_y=L + 0.5)],
            duration=3.2),
        "near_serve": dict(
            shots=[ShotSpec((-2.4, 5.6), 50.0, 0.05, "slice", start=(0.45, -L - 0.2, 2.8)),
                   ShotSpec((0.6, -9.2), 26.0, 0.10, "top", hit_y=L + 0.6)],
            toss={"p": (0.45, -L - 0.2, 1.5), "v": (0.0, 0.05, 5.1)},
            t_start=0.52, duration=2.6),
        "far_serve_long_return": dict(
            shots=[ShotSpec((2.1, -5.7), 46.0, 0.05, "slice", start=(-0.5, L + 0.3, 2.75)),
                   ShotSpec((-1.0, 6.5), 30.0, 0.12, "top", hit_y=L - 0.4),
                   ShotSpec((3.0, -12.05), 28.0, 0.10, "top", hit_y=L + 0.4)],
            duration=3.4),
    }


def make_clip(name, out_dir, cam=None, **render_kw):
    sc = scenarios()[name]
    cam = cam or default_camera()
    truth = simulate(sc["shots"], t_start=sc.get("t_start", 0.12), duration=sc["duration"], toss=sc.get("toss"))
    out = Path(out_dir) / f"{name}.mp4"
    gt = render_clip(out, truth, cam, duration=sc["duration"], **render_kw)
    return out, gt
