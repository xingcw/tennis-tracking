"""Ball flight model: gravity + quadratic drag (+ optional Magnus), batched RK4.

    a = -g z_hat - k |v| v + |v| (c x v)

k = 0.5 rho Cd A / m (1/m). c is a Magnus vector (1/m) along the spin axis:
|c| = 0.5 rho C_L A / m.
"""
from __future__ import annotations

import numpy as np

G = 9.81
RHO_AIR = 1.21
BALL_MASS = 0.0577
BALL_RADIUS = 0.0335
BALL_AREA = np.pi * BALL_RADIUS ** 2


def drag_k(cd: float = 0.55, rho: float = RHO_AIR) -> float:
    return 0.5 * rho * cd * BALL_AREA / BALL_MASS


def magnus_c(cl: float, axis, rho: float = RHO_AIR) -> np.ndarray:
    axis = np.asarray(axis, float)
    return 0.5 * rho * cl * BALL_AREA / BALL_MASS * axis / np.linalg.norm(axis)


K_DEFAULT = drag_k()


def accel(v, k, g, c=None):
    """v: (B,3); k,g: (B,) or scalar; c: (B,3) or None."""
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    a = -np.asarray(k).reshape(-1, 1) * s * v
    a[:, 2] -= np.asarray(g).reshape(-1) if np.ndim(g) else g
    if c is not None:
        a += s * np.cross(c, v)
    return a


def _rk4(p, v, h, k, g, c):
    def f(pp, vv):
        return vv, accel(vv, k, g, c)
    k1p, k1v = f(p, v)
    k2p, k2v = f(p + 0.5 * h * k1p, v + 0.5 * h * k1v)
    k3p, k3v = f(p + 0.5 * h * k2p, v + 0.5 * h * k2v)
    k4p, k4v = f(p + h * k3p, v + h * k3v)
    return (p + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p),
            v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


def propagate(p0, v0, t0, times, k=K_DEFAULT, g=G, c=None, max_step=1 / 230):
    """State at each of `times` starting from (p0,v0) at t0. Works forwards and backwards.

    p0, v0: (3,) or (B,3). Returns P, V with shape (B, len(times), 3) (B=1 if unbatched).
    """
    p0 = np.atleast_2d(np.asarray(p0, float))
    v0 = np.atleast_2d(np.asarray(v0, float))
    B = p0.shape[0]
    k = np.broadcast_to(np.asarray(k, float), (B,)).copy()
    g = np.broadcast_to(np.asarray(g, float), (B,)).copy()
    if c is not None:
        c = np.broadcast_to(np.asarray(c, float), (B, 3)).copy()
    times = np.asarray(times, float)
    P = np.empty((B, len(times), 3))
    V = np.empty((B, len(times), 3))
    order = np.argsort(times)
    fwd = [i for i in order if times[i] >= t0]
    bwd = [i for i in order[::-1] if times[i] < t0]
    for idxs in (fwd, bwd):
        p, v, t = p0.copy(), v0.copy(), float(t0)
        for i in idxs:
            dt = times[i] - t
            n = max(1, int(np.ceil(abs(dt) / max_step - 1e-9)))
            h = dt / n
            for _ in range(n):
                p, v = _rk4(p, v, h, k, g, c)
            t = times[i]
            P[:, i] = p
            V[:, i] = v
    return P, V


def time_to_height(p0, v0, z_target, k=K_DEFAULT, g=G, c=None, t_max=5.0, step=1 / 2000):
    """First time (>0) at which a descending ball reaches z_target, or None."""
    p, v = np.atleast_2d(p0).astype(float), np.atleast_2d(v0).astype(float)
    t = 0.0
    while t < t_max:
        pn, vn = _rk4(p, v, step, k, g, c)
        if pn[0, 2] <= z_target and vn[0, 2] < 0:
            # linear interpolation inside the step
            frac = (p[0, 2] - z_target) / max(p[0, 2] - pn[0, 2], 1e-12)
            return t + frac * step
        p, v, t = pn, vn, t + step
    return None
