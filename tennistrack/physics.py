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
    Uses the Numba kernel when available (same RK4 steps, ~50x faster), else pure numpy.
    """
    p0 = np.atleast_2d(np.asarray(p0, float))
    v0 = np.atleast_2d(np.asarray(v0, float))
    B = p0.shape[0]
    k = np.broadcast_to(np.asarray(k, float), (B,)).copy()
    g = np.broadcast_to(np.asarray(g, float), (B,)).copy()
    if c is not None:
        c = np.broadcast_to(np.asarray(c, float), (B, 3)).copy()
    times = np.asarray(times, float)
    if _nb_propagate is not None:
        cc = np.zeros((B, 3)) if c is None else c
        return _nb_propagate(p0, v0, float(t0), times, k, g, cc, c is not None, float(max_step))
    return _propagate_np(p0, v0, t0, times, k, g, c, max_step)


def _propagate_np(p0, v0, t0, times, k, g, c, max_step):
    B = p0.shape[0]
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


try:
    import numba as _numba

    @_numba.njit(cache=True, fastmath=False)
    def _acc(v0, v1, v2, k, g, c0, c1, c2, spin, out):
        s = np.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        a0 = -k * s * v0
        a1 = -k * s * v1
        a2 = -k * s * v2 - g
        if spin:
            a0 += s * (c1 * v2 - c2 * v1)
            a1 += s * (c2 * v0 - c0 * v2)
            a2 += s * (c0 * v1 - c1 * v0)
        out[0] = a0
        out[1] = a1
        out[2] = a2

    @_numba.njit(cache=True, fastmath=False)
    def _nb_propagate(p0, v0, t0, times, k, g, c, spin, max_step):
        B = p0.shape[0]
        T = times.shape[0]
        P = np.empty((B, T, 3))
        V = np.empty((B, T, 3))
        order = np.argsort(times, kind="mergesort")
        a1 = np.empty(3)
        a2 = np.empty(3)
        a3 = np.empty(3)
        a4 = np.empty(3)
        for b in range(B):
            kb, gb = k[b], g[b]
            c0, c1, c2 = c[b, 0], c[b, 1], c[b, 2]
            for direction in range(2):
                p = p0[b].copy()
                v = v0[b].copy()
                t = t0
                for jj in range(T):
                    i = order[jj] if direction == 0 else order[T - 1 - jj]
                    if direction == 0 and times[i] < t0:
                        continue
                    if direction == 1 and times[i] >= t0:
                        continue
                    dt = times[i] - t
                    n = max(1, int(np.ceil(abs(dt) / max_step - 1e-9)))
                    h = dt / n
                    for _ in range(n):
                        _acc(v[0], v[1], v[2], kb, gb, c0, c1, c2, spin, a1)
                        _acc(v[0] + 0.5 * h * a1[0], v[1] + 0.5 * h * a1[1], v[2] + 0.5 * h * a1[2],
                             kb, gb, c0, c1, c2, spin, a2)
                        _acc(v[0] + 0.5 * h * a2[0], v[1] + 0.5 * h * a2[1], v[2] + 0.5 * h * a2[2],
                             kb, gb, c0, c1, c2, spin, a3)
                        _acc(v[0] + h * a3[0], v[1] + h * a3[1], v[2] + h * a3[2],
                             kb, gb, c0, c1, c2, spin, a4)
                        for d in range(3):
                            # k1p=v, k2p=v+h/2*a1, k3p=v+h/2*a2, k4p=v+h*a3
                            p[d] = p[d] + h / 6 * (v[d] + 2 * (v[d] + 0.5 * h * a1[d])
                                                   + 2 * (v[d] + 0.5 * h * a2[d]) + (v[d] + h * a3[d]))
                            v[d] = v[d] + h / 6 * (a1[d] + 2 * a2[d] + 2 * a3[d] + a4[d])
                    t = times[i]
                    for d in range(3):
                        P[b, i, d] = p[d]
                        V[b, i, d] = v[d]
        return P, V
except ImportError:  # numba is optional
    _nb_propagate = None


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
