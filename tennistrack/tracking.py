"""2-D multi-candidate ball tracking: constant-acceleration Kalman + Mahalanobis gating.

Several tentative tracks may run at once (ball, shadow mis-detections, a yellow shirt…);
afterwards `select_ball_track` stitches the best non-overlapping confirmed tracks into
one ball trajectory. Timestamps are real (VFR-safe): dt comes from the frame times.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detection import Detection


def _F(dt):
    F = np.eye(6)
    for i in range(2):
        F[i, i + 2] = dt
        F[i, i + 4] = 0.5 * dt * dt
        F[i + 2, i + 4] = dt
    return F


def _Q(dt, q):
    # white-noise jerk model, per axis
    q1 = np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                   [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                   [dt ** 3 / 6, dt ** 2 / 2, dt]]) * q
    Q = np.zeros((6, 6))
    for i in range(2):
        idx = [i, i + 2, i + 4]
        Q[np.ix_(idx, idx)] = q1
    return Q


H = np.zeros((2, 6))
H[0, 0] = H[1, 1] = 1


@dataclass
class TrackerConfig:
    meas_sigma_px: float = 1.5
    jerk_q: float = 1.5e14         # (px/s^3)^2/Hz: ~3 px 1-frame slack at 240 fps (bounces are abrupt)
    init_vel_sigma: float = 4000.0  # px/s
    init_acc_sigma: float = 20000.0  # px/s^2
    gate_chi2: float = 16.0         # ~99.97% for 2 dof
    max_init_jump_px: float = 120.0  # first association of a new track (1 frame)
    confirm_hits: int = 4
    max_miss_tentative: int = 2
    max_miss_confirmed: int = 10

    @classmethod
    def for_fps(cls, fps: float, slack_px: float = 8.0, **kw) -> "TrackerConfig":
        """Same 1-frame prediction slack (px) at any frame rate. The default jerk_q gives
        ~3 px at 240 fps; at 30 fps the same q would allow ~550 px and tracks would jump
        between balls."""
        dt = 1.0 / fps
        d = dict(jerk_q=slack_px ** 2 * 20 / dt ** 5,
                 max_miss_confirmed=max(3, round(10 * fps / 240)))
        d.update(kw)
        return cls(**d)


@dataclass
class Track:
    tid: int
    x: np.ndarray
    P: np.ndarray
    t: float
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    # history: (frame_idx, t, u, v, detected, score)
    hist: list = field(default_factory=list)

    def detected_points(self):
        return [h for h in self.hist if h[4]]


class BallTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next = 0

    def _new(self, det: Detection, fi, t):
        c = self.cfg
        x = np.array([det.u, det.v, 0, 0, 0, 0], float)
        P = np.diag([c.meas_sigma_px ** 2] * 2 + [c.init_vel_sigma ** 2] * 2 + [c.init_acc_sigma ** 2] * 2)
        tr = Track(self._next, x, P, t)
        tr.hist.append((fi, t, det.u, det.v, True, det.score))
        self._next += 1
        self.tracks.append(tr)

    def step(self, fi: int, t: float, dets: list[Detection]):
        c = self.cfg
        R = np.eye(2) * c.meas_sigma_px ** 2
        preds = []
        for tr in self.tracks:
            dt = max(t - tr.t, 1e-6)
            F = _F(dt)
            x = F @ tr.x
            P = F @ tr.P @ F.T + _Q(dt, c.jerk_q)
            preds.append((x, P))
        # cost matrix (Mahalanobis^2), gated
        big = 1e6
        C = np.full((len(self.tracks), len(dets)), big)
        for i, (tr, (x, P)) in enumerate(zip(self.tracks, preds)):
            S = H @ P @ H.T + R
            Si = np.linalg.inv(S)
            for j, d in enumerate(dets):
                r = np.array([d.u, d.v]) - x[:2]
                m2 = float(r @ Si @ r)
                if tr.hits == 1 and np.hypot(*r) > c.max_init_jump_px:
                    continue
                if m2 < c.gate_chi2:
                    # prefer confirmed tracks and high-score detections
                    C[i, j] = m2 - (2.0 if tr.confirmed else 0.0) - 1.0 * d.score
        assigned_t, assigned_d = set(), set()
        if C.size:
            rows, cols = linear_sum_assignment(C)
            for i, j in zip(rows, cols):
                if C[i, j] < big / 2:
                    assigned_t.add(i)
                    assigned_d.add(j)
                    x, P = preds[i]
                    S = H @ P @ H.T + R
                    Kg = P @ H.T @ np.linalg.inv(S)
                    z = np.array([dets[j].u, dets[j].v])
                    tr = self.tracks[i]
                    tr.x = x + Kg @ (z - x[:2])
                    tr.P = (np.eye(6) - Kg @ H) @ P
                    tr.t = t
                    tr.hits += 1
                    tr.misses = 0
                    if tr.hits >= c.confirm_hits:
                        tr.confirmed = True
                    tr.hist.append((fi, t, z[0], z[1], True, dets[j].score))
        survivors = []
        for i, tr in enumerate(self.tracks):
            if i not in assigned_t:
                x, P = preds[i]
                tr.x, tr.P, tr.t = x, P, t
                tr.misses += 1
                tr.hist.append((fi, t, x[0], x[1], False, 0.0))
                lim = c.max_miss_confirmed if tr.confirmed else c.max_miss_tentative
                if tr.misses > lim:
                    self._finish(tr)
                    continue
            survivors.append(tr)
        self.tracks = survivors
        for j, d in enumerate(dets):
            if j not in assigned_d:
                self._new(d, fi, t)

    def _finish(self, tr):
        # drop trailing coasted samples
        while tr.hist and not tr.hist[-1][4]:
            tr.hist.pop()
        if tr.confirmed:
            self.finished.append(tr)

    def finish(self):
        for tr in self.tracks:
            self._finish(tr)
        self.tracks = []
        return self.finished


def track_quality(tr: Track) -> float:
    pts = np.array([(h[2], h[3]) for h in tr.detected_points()])
    if len(pts) < 2:
        return 0.0
    path = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    score = np.mean([h[5] for h in tr.detected_points()])
    frames = np.array([h[0] for h in tr.detected_points()], float)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.maximum(np.diff(frames), 1)
    # a ball almost always moves > 1 px/frame; heads, shoulders, rackets drift slowly
    speed_factor = min(float(np.median(step)) / 1.5, 1.0)
    return len(pts) * (0.5 + score) * min(path / 50.0, 1.0) * speed_factor


def select_ball_track(tracks: list[Track], min_detections=6, min_path_px=25.0):
    """Greedy: best tracks first, keep a track's frames not already claimed.

    Returns a list of runs; each run is an array of rows (frame_idx, t, u, v, detected,
    score). Each run comes from one Kalman track (contiguous, possibly with coasted gaps).
    """
    cands = []
    for tr in tracks:
        det = tr.detected_points()
        if len(det) < min_detections:
            continue
        pts = np.array([(h[2], h[3]) for h in det])
        if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < min_path_px:
            continue
        cands.append(tr)
    cands.sort(key=track_quality, reverse=True)
    claimed: set[int] = set()
    runs = []
    for tr in cands:
        rows = [h for h in tr.hist if h[0] not in claimed]
        frames = {h[0] for h in tr.hist}
        overlap = len(frames & claimed) / max(len(frames), 1)
        if overlap > 0.5:
            continue
        # keep the longest contiguous piece not claimed
        pieces, cur = [], []
        for h in rows:
            if cur and h[0] != cur[-1][0] + 1:
                pieces.append(cur)
                cur = []
            cur.append(h)
        if cur:
            pieces.append(cur)
        for pc in pieces:
            nd = sum(1 for h in pc if h[4])
            if nd >= min_detections:
                runs.append(np.array(pc, float))
                claimed |= {int(h[0]) for h in pc}
    runs.sort(key=lambda r: r[0, 0])
    return runs


def moving_ball_runs(tracks: list[Track], min_detections=6, min_speed_px_s=150.0,
                     link_s=0.3, link_px=40.0):
    """Multi-ball alternative to select_ball_track (several balls in play / rolling around).

    Keeps every confirmed track whose median image speed is at least min_speed_px_s
    (rolling / resting balls and slow distractors are dropped), then links a track to one
    that starts where it would have got to: within link_s, and within link_px (+ half the
    distance travelled) of a constant-velocity prediction from its last samples. That
    bridges tracks broken by the net post / net band, a bounce or a short occlusion.
    Returns runs like select_ball_track, but they may overlap in time (different balls).
    """
    good = []
    for tr in tracks:
        det = tr.detected_points()
        if len(det) < min_detections:
            continue
        pts = np.array([(h[1], h[2], h[3]) for h in det])
        sp = np.linalg.norm(np.diff(pts[:, 1:], axis=0), axis=1) / np.maximum(np.diff(pts[:, 0]), 1e-6)
        if np.median(sp) < min_speed_px_s:
            continue
        good.append([h for h in tr.hist])
    good.sort(key=lambda h: h[0][1])

    def end_velocity(r):
        d = [h for h in r if h[4]][-4:]
        if len(d) < 2:
            return np.zeros(2)
        return np.array([d[-1][2] - d[0][2], d[-1][3] - d[0][3]]) / max(d[-1][1] - d[0][1], 1e-6)

    runs: list[list] = []
    for h in good:
        best = None
        for r in runs:
            last = r[-1]
            gap = h[0][1] - last[1]
            if not 0 < gap <= link_s:
                continue
            vel = end_velocity(r)
            pred = np.array([last[2], last[3]]) + vel * gap
            d = np.hypot(h[0][2] - pred[0], h[0][3] - pred[1])
            if d <= link_px + 0.5 * np.linalg.norm(vel) * gap and (best is None or d < best[0]):
                best = (d, r)
        if best is not None:
            best[1].extend(h)
        else:
            runs.append(list(h))
    return [np.array(r, float) for r in sorted(runs, key=lambda r: r[0][1])]
