"""Monocular 3-D trajectory fitting for one ballistic segment (between hits/bounces).

Unknowns: ball position and velocity at a reference time (+ optionally g, Magnus vector).
Observations: undistorted pixel positions with real timestamps. Gravity fixes the metric
scale, so a single calibrated camera can recover the 3-D arc; known 3-D points (e.g. a
bounce back-projected onto the court plane) can be added as position priors and
make depth much better conditioned.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .camera import Camera
from .physics import G, K_DEFAULT, propagate


@dataclass
class PositionPrior:
    t: float
    xyz: np.ndarray            # target
    sigma: np.ndarray          # per-axis std (m); use np.inf to leave an axis free


@dataclass
class FitConfig:
    sigma_px: float = 1.0
    k: float = K_DEFAULT       # drag coefficient (Cd 0.55)
    fit_g: bool = False        # self-check: g free
    fit_spin: bool = False     # constant Magnus vector
    spin_prior_sigma: float = 0.01
    loss: str = "soft_l1"
    f_scale: float = 3.0       # in sigma units


@dataclass
class FitResult:
    t_ref: float
    p: np.ndarray
    v: np.ndarray
    g: float
    c: np.ndarray | None
    k: float
    rms_px: float
    n_obs: int
    cov: np.ndarray | None = None
    resid_px: np.ndarray | None = None
    times: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def state(self, times):
        P, V = propagate(self.p, self.v, self.t_ref, np.atleast_1d(times), k=self.k, g=self.g, c=self.c)
        return P[0], V[0]

    def speed_at(self, t) -> float:
        return float(np.linalg.norm(self.state([t])[1][0]))

    def speed_sigma_at(self, t, cam=None) -> float | None:
        """1-sigma speed uncertainty at time t, by linear propagation of the fit covariance."""
        if self.cov is None:
            return None
        th0 = np.concatenate([self.p, self.v])
        eps = 1e-4

        def spd(th):
            _, V = propagate(th[:3], th[3:6], self.t_ref, [t], k=self.k, g=self.g, c=self.c)
            return np.linalg.norm(V[0, 0])
        J = np.array([(spd(th0 + eps * e) - spd(th0 - eps * e)) / (2 * eps) for e in np.eye(6)])
        C = self.cov[:6, :6]
        return float(np.sqrt(max(J @ C @ J, 0)))


def _project_batch(cam: Camera, X):
    """X (B,N,3) -> (B,N,2) undistorted pixels."""
    Xc = X @ cam.R.T + cam.tvec
    uvw = Xc @ cam.K.T
    z = uvw[..., 2:3]
    z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    return uvw[..., :2] / z, Xc[..., 2]


def linear_init(cam: Camera, t, uv, t_ref, k=K_DEFAULT, g=G, iters=4, priors=()):
    """Closed-form-ish initial (p, v) at t_ref.

    With X(t) = p + v*dt + d(t) where d(t) is the (known) gravity/drag displacement,
    each pixel gives 2 linear equations in (p, v) (DLT). d(t) is first pure gravity,
    then re-estimated from the current solution with drag (fixed-point iterations).
    """
    P = cam.P
    dt = np.asarray(t) - t_ref
    d = np.zeros((len(dt), 3))
    d[:, 2] = -0.5 * g * dt ** 2
    w = np.ones(len(dt))
    sol = None
    for it in range(iters):
        A, b = [], []
        for i in range(len(dt)):
            for r in (uv[i, 0] * P[2] - P[0], uv[i, 1] * P[2] - P[1]):
                r3 = r[:3] * w[i]
                A.append(np.concatenate([r3, r3 * dt[i]]))
                b.append(-(r[3] * w[i] + r3 @ d[i]))
        for pr in priors:  # soft position priors (in metres, weighted relative to ~1px)
            for ax in range(3):
                if np.isfinite(pr.sigma[ax]):
                    row = np.zeros(6)
                    row[ax] = 1.0
                    row[3 + ax] = pr.t - t_ref
                    wt = 1.0 / max(pr.sigma[ax], 1e-3) * 1e-3 * np.mean(np.abs(cam.K[0, 0]))
                    A.append(row * wt)
                    b.append(wt * (pr.xyz[ax]))  # displacement d ignored at prior (small)
        A, b = np.array(A), np.array(b)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        p, v = sol[:3], sol[3:]
        # depth reweighting -> approximately geometric error
        X = p + np.outer(dt, v) + d
        depth = (X @ cam.R.T + cam.tvec)[:, 2]
        w = 1.0 / np.clip(depth, 0.5, None)
        # drag-aware displacement for the next iteration
        Pp, _ = propagate(p, v, t_ref, t, k=k, g=g)
        d = Pp[0] - (p + np.outer(dt, v))
    return sol[:3], sol[3:]


def fit_segment(cam: Camera, t, uv, cfg: FitConfig | None = None, t_ref=None, priors=(),
                init=None) -> FitResult:
    """Robust staged fit: linear init -> drag-only LM -> full model (+priors).

    The full model (spin and/or priors) is started both from the drag-only solution and
    from a prior-aware linear init; the lower-cost solution wins.
    """
    cfg = cfg or FitConfig()
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    if t_ref is None:
        t_ref = float(t[0])
    if init is not None:
        return _fit(cam, t, uv, cfg, t_ref, priors, init)
    base_cfg = FitConfig(sigma_px=cfg.sigma_px, k=cfg.k, loss=cfg.loss, f_scale=cfg.f_scale)
    p0, v0 = linear_init(cam, t, uv, t_ref, k=cfg.k)
    base = _fit(cam, t, uv, base_cfg, t_ref, (), (p0, v0))
    simple = not (cfg.fit_g or cfg.fit_spin or priors)
    if simple:
        return base
    cands = [_fit(cam, t, uv, cfg, t_ref, priors, (base.p, base.v))]
    if priors:
        try:
            p1, v1 = linear_init(cam, t, uv, t_ref, k=cfg.k, priors=priors)
            if np.all(np.isfinite(p1)) and np.all(np.isfinite(v1)):
                cands.append(_fit(cam, t, uv, cfg, t_ref, priors, (p1, v1)))
        except np.linalg.LinAlgError:   # degenerate prior (e.g. from a diverged neighbour fit)
            pass
    best = min(cands, key=lambda r: r.extra["cost"])
    best.extra["drag_only"] = {"p": base.p.tolist(), "v": base.v.tolist(), "rms_px": base.rms_px}
    return best


def _fit(cam, t, uv, cfg, t_ref, priors, init) -> FitResult:
    p0, v0 = init
    th0 = [*p0, *v0]
    if cfg.fit_g:
        th0.append(G)
    if cfg.fit_spin:
        th0 += [0.0, 0.0, 0.0]
    th0 = np.array(th0, float)
    nobs = len(t)

    def unpack(TH):
        TH = np.atleast_2d(TH)
        p, v = TH[:, :3], TH[:, 3:6]
        i = 6
        g = TH[:, i] if cfg.fit_g else np.full(len(TH), G)
        i += int(cfg.fit_g)
        c = TH[:, i:i + 3] if cfg.fit_spin else None
        return p, v, g, c

    prior_times = [pr.t for pr in priors]
    all_times = np.concatenate([t, prior_times]) if priors else t

    def resid_batch(TH):
        p, v, g, c = unpack(TH)
        X, _ = propagate(p, v, t_ref, all_times, k=cfg.k, g=g, c=c)
        uvp, depth = _project_batch(cam, X[:, :nobs])
        r = ((uvp - uv[None]) / cfg.sigma_px).reshape(len(TH), -1)
        r = np.where(np.repeat(depth, 2, axis=1) > 0.2, r, 1e3)
        parts = [r]
        for j, pr in enumerate(priors):
            sig = np.where(np.isfinite(pr.sigma), pr.sigma, np.inf)
            parts.append(np.where(np.isfinite(sig), (X[:, nobs + j] - pr.xyz) / sig, 0.0))
        if cfg.fit_spin:
            parts.append(c / cfg.spin_prior_sigma)
        return np.concatenate(parts, axis=1)

    steps = np.array([1e-4] * 3 + [1e-4] * 3 + ([1e-4] if cfg.fit_g else []) + ([1e-5] * 3 if cfg.fit_spin else []))

    def fun(th):
        return resid_batch(th[None])[0]

    def jac(th):
        TH = np.vstack([th, th + np.diag(steps)])
        R = resid_batch(TH)
        return ((R[1:] - R[0]) / steps[:, None]).T

    sol = least_squares(fun, th0, jac=jac, loss=cfg.loss, f_scale=cfg.f_scale, method="trf",
                        x_scale="jac", max_nfev=200)
    p, v, g, c = unpack(sol.x)
    r_img = sol.fun[: 2 * nobs].reshape(-1, 2) * cfg.sigma_px
    rms = float(np.sqrt(np.mean(np.sum(r_img ** 2, axis=1))))
    try:
        J = sol.jac
        dof = max(len(sol.fun) - len(sol.x), 1)
        s2 = max(2 * np.sum(sol.cost) / dof, 1.0)  # inflate if residuals exceed sigma
        cov = np.linalg.inv(J.T @ J) * s2
    except np.linalg.LinAlgError:
        cov = None
    return FitResult(t_ref=t_ref, p=p[0], v=v[0], g=float(g[0]), c=None if c is None else c[0],
                     k=cfg.k, rms_px=rms, n_obs=nobs, cov=cov,
                     resid_px=np.linalg.norm(r_img, axis=1), times=t,
                     extra={"cost": float(sol.cost), "nfev": int(sol.nfev)})


@dataclass
class PairResult:
    kind: str
    t_event: float
    p_event: np.ndarray
    v_in: np.ndarray
    v_out: np.ndarray
    fit_a: FitResult
    fit_b: FitResult
    gap_m: float          # remaining mismatch between the two arcs at the event
    rms_px: float


def fit_pair(cam: Camera, tA, uvA, tB, uvB, kind: str, t_guess: float, init_a: FitResult,
             init_b: FitResult, cfg: FitConfig | None = None, t_event_fixed: float | None = None,
             z_event: float = 0.0335, sigma_join_m: float = 0.01, window_s: float = 0.05) -> PairResult:
    """Fit the arcs before (A) and after (B) a bounce or hit jointly.

    The arcs must meet at the event: for a bounce, at the instant A descends to ball-radius
    height (that time is solved, not taken from the image kink); for a hit, at the closest
    approach of the two arcs (or at t_event_fixed, e.g. from audio). Joining the two arcs
    shares their depth information, which is what pins down a monocular trajectory.
    """
    cfg = cfg or FitConfig()
    tA, uvA, tB, uvB = (np.asarray(a, float) for a in (tA, uvA, tB, uvB))
    ta_ref, tb_ref = float(tA[-1]), float(tB[0])
    pa0, va0 = init_a.state([ta_ref])
    pb0, vb0 = init_b.state([tb_ref])
    th0 = [*pa0[0], *va0[0], *pb0[0], *vb0[0]]
    if cfg.fit_spin:
        th0 += [0.0] * 6
    th0 = np.array(th0)
    grid = np.linspace(min(t_guess, ta_ref) - window_s * 0.2, max(t_guess, tb_ref) + window_s, 120)
    nA, nB = len(tA), len(tB)

    def unpack(TH):
        TH = np.atleast_2d(TH)
        pa, va, pb, vb = TH[:, 0:3], TH[:, 3:6], TH[:, 6:9], TH[:, 9:12]
        ca = TH[:, 12:15] if cfg.fit_spin else None
        cb = TH[:, 15:18] if cfg.fit_spin else None
        return pa, va, pb, vb, ca, cb

    def event_time(PA, PB):
        """per batch member: event time on the grid (interpolated)."""
        out = np.empty(len(PA))
        for i in range(len(PA)):
            if t_event_fixed is not None:
                out[i] = t_event_fixed
            elif kind == "bounce":
                z = PA[i, :, 2] - z_event
                idx = np.nonzero((z[:-1] > 0) & (z[1:] <= 0))[0]
                if len(idx):
                    j = idx[0]
                    f = z[j] / (z[j] - z[j + 1])
                    out[i] = grid[j] + f * (grid[j + 1] - grid[j])
                else:
                    out[i] = grid[int(np.argmin(np.abs(z)))]
            else:
                d = np.linalg.norm(PA[i] - PB[i], axis=1)
                out[i] = grid[int(np.argmin(d))]
        return out

    def interp(P, ts):
        # P (B, G, 3) on grid -> (B, 3) at per-batch ts
        j = np.clip(np.searchsorted(grid, ts) - 1, 0, len(grid) - 2)
        f = ((ts - grid[j]) / (grid[j + 1] - grid[j]))[:, None]
        b = np.arange(len(P))
        return P[b, j] * (1 - f) + P[b, j + 1] * f

    def resid_batch(TH):
        pa, va, pb, vb, ca, cb = unpack(TH)
        XA, _ = propagate(pa, va, ta_ref, np.concatenate([tA, grid]), k=cfg.k, g=G, c=ca)
        XB, _ = propagate(pb, vb, tb_ref, np.concatenate([tB, grid]), k=cfg.k, g=G, c=cb)
        uA, dA = _project_batch(cam, XA[:, :nA])
        uB, dB = _project_batch(cam, XB[:, :nB])
        rA = ((uA - uvA[None]) / cfg.sigma_px).reshape(len(TH), -1)
        rB = ((uB - uvB[None]) / cfg.sigma_px).reshape(len(TH), -1)
        GA, GB = XA[:, nA:], XB[:, nB:]
        te = event_time(GA, GB)
        pA_e, pB_e = interp(GA, te), interp(GB, te)
        join = (pA_e - pB_e) / sigma_join_m
        parts = [rA, rB, join]
        if kind == "bounce":
            parts.append(((pA_e[:, 2] - z_event) / 0.005)[:, None])
        if cfg.fit_spin:
            parts += [ca / cfg.spin_prior_sigma, cb / cfg.spin_prior_sigma]
        R = np.concatenate(parts, axis=1)
        bad = np.concatenate([dA, dB], axis=1).min(axis=1) < 0.2
        R[bad] = 1e3
        return R, te, pA_e

    steps = np.full(len(th0), 1e-4)
    if cfg.fit_spin:
        steps[12:] = 1e-5

    def fun(th):
        return resid_batch(th[None])[0][0]

    def jac(th):
        R = resid_batch(np.vstack([th, th + np.diag(steps)]))[0]
        return ((R[1:] - R[0]) / steps[:, None]).T

    sol = least_squares(fun, th0, jac=jac, loss=cfg.loss, f_scale=cfg.f_scale, method="trf",
                        x_scale="jac", max_nfev=200)
    R, te, pe = resid_batch(sol.x[None])
    pa, va, pb, vb, ca, cb = unpack(sol.x)
    fa = FitResult(ta_ref, pa[0], va[0], G, None if ca is None else ca[0], cfg.k, 0.0, nA)
    fb = FitResult(tb_ref, pb[0], vb[0], G, None if cb is None else cb[0], cfg.k, 0.0, nB)
    _, vin = fa.state([te[0]])
    _, vout = fb.state([te[0]])
    pb_e = fb.state([te[0]])[0][0]
    img = R[0, : 2 * (nA + nB)].reshape(-1, 2) * cfg.sigma_px
    rms = float(np.sqrt(np.mean(np.sum(img ** 2, axis=1))))
    fa.rms_px = float(np.sqrt(np.mean(np.sum(img[:nA] ** 2, axis=1))))
    fb.rms_px = float(np.sqrt(np.mean(np.sum(img[nA:] ** 2, axis=1))))
    return PairResult(kind, float(te[0]), pe[0], vin[0], vout[0], fa, fb,
                      float(np.linalg.norm(pe[0] - pb_e)), rms)
