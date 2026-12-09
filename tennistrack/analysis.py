"""From a 2-D ball trajectory to 3-D arcs, hits, bounces, speeds and shots."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audio import SPEED_OF_SOUND
from .camera import Camera
from .court import BALL_RADIUS, NET_CENTER_HEIGHT, NET_POST_HEIGHT, NET_POST_X, line_call
from .fitting import FitConfig, FitResult, PositionPrior, fit_pair, fit_segment
from .physics import K_DEFAULT
from .segmentation import extend_arcs, fill_gaps, segment_by_arcs


@dataclass
class AnalysisConfig:
    sigma_px: float = 1.0
    min_points: int = 10
    reliable_points: int = 20
    break_px: float = 3.0          # arc ends when the next frames miss the prediction by this
    merge_max_gap_s: float = 0.3
    bounce_max_z: float = 0.6
    fit_spin: bool = True
    fit_g_check: bool = True
    audio_window_s: float = 0.03
    audio_lookback_s: float = 0.08
    max_pair_gap_s: float = 0.25
    max_hit_join_gap_s: float = 0.06
    toss_max_speed: float = 10.0
    max_bounce_extrap_s: float = 0.15
    baseline_extrap_y: float = 11.885   # no hit sound: extrapolate an unseen hit back to here
    max_hit_extrap_s: float = 0.8      # hit sound search window before the first sighting
    max_baseline_extrap_s: float = 1.3  # geometric fallback (ball unseen over half the court)
    max_speed_kmh: float = 150.0        # faster shots are fitting errors for club players (pros: ~200+)
    # sample counts below are for 240 fps; use AnalysisConfig.for_fps for other rates
    seed_points: int = 14          # first fit of a new arc
    block_points: int = 6          # arc growth step
    extend_max_miss: int = 30      # frames without a candidate before an arc stops growing
    extend_refit_every: int = 6
    fill_min_len: int = 10         # chain length to start a new arc from raw candidates

    @classmethod
    def for_fps(cls, fps: float, **kw) -> "AnalysisConfig":
        """Scale the per-sample counts to a frame rate (times stay the same)."""
        s = fps / 240.0
        d = dict(min_points=max(6, round(10 * s)), reliable_points=max(8, round(20 * s)),
                 seed_points=max(6, round(14 * s)), block_points=max(2, round(6 * s)),
                 extend_max_miss=max(4, round(30 * s)), extend_refit_every=max(3, round(6 * s)),
                 fill_min_len=max(5, round(10 * s)))
        d.update(kw)
        return cls(**d)


@dataclass
class Segment:
    i0: int
    i1: int                         # exclusive
    fit: FitResult | None = None
    start: dict = field(default_factory=lambda: {"type": "track_start"})
    end: dict = field(default_factory=lambda: {"type": "track_end"})
    reliable: bool = True
    toss: bool = False
    idx: np.ndarray | None = None   # inlier sample indices (defaults to i0..i1)

    def ix(self):
        return np.arange(self.i0, self.i1) if self.idx is None else self.idx


def _fit(cam, t, uv, cfg: AnalysisConfig, priors=(), spin=None, fit_g=False):
    fc = FitConfig(sigma_px=cfg.sigma_px, fit_spin=cfg.fit_spin if spin is None else spin, fit_g=fit_g)
    return fit_segment(cam, t, uv, fc, priors=priors)


def net_height_at(x):
    a = min(abs(x), NET_POST_X) / NET_POST_X
    return NET_CENTER_HEIGHT + a * (NET_POST_HEIGHT - NET_CENTER_HEIGHT)


def _closest_time(fa: FitResult, fb: FitResult, t_lo, t_hi):
    grid = np.linspace(t_lo, t_hi, 80)
    pa, _ = fa.state(grid)
    pb, _ = fb.state(grid)
    j = int(np.argmin(np.linalg.norm(pa - pb, axis=1)))
    return float(grid[j])


def _plausible(f: FitResult, cam: Camera, t0, t1) -> bool:
    """Reject fits that put the ball somewhere impossible (monocular depth flips)."""
    P, V = f.state(np.linspace(t0, t1, 10))
    if np.any(np.abs(P[:, 0]) > 15) or np.any(np.abs(P[:, 1]) > 22) or np.any(P[:, 2] < -0.3) \
            or np.any(P[:, 2] > 12):
        return False
    sp = np.linalg.norm(V, axis=1)
    return bool(np.all(sp < 75))      # 270 km/h


def _audio_splits(cam, arcs, aud, fit_fn, cfg, log):
    """Split arcs at impact sounds the image path hides (e.g. the opponent's hit far down
    the line of sight, or a bounce seen through the net)."""
    out = []
    for et, eu, _ in arcs:
        pieces = [(et, eu)]
        changed = True
        while changed:
            changed = False
            new = []
            for pt, pu in pieces:
                f = fit_fn(pt, pu)
                sig_all = _rsig(cam, f, pt, pu)
                best = None
                for ta in aud:
                    th = ta
                    for _ in range(3):
                        d = np.linalg.norm(f.state([th])[0][0] - cam.center)
                        th = ta - min(d, 40.0) / SPEED_OF_SOUND
                    k = int(np.searchsorted(pt, th))
                    if 0 < k < cfg.min_points and len(pt) - k >= cfg.min_points:
                        best = (np.inf, k, th)        # too few samples before the impact: drop them
                        break
                    if 0 < len(pt) - k < cfg.min_points and k >= cfg.min_points:
                        best = (np.inf, k, th)
                        break
                    if k < cfg.min_points or len(pt) - k < cfg.min_points:
                        continue
                    fl, fr = fit_fn(pt[:k], pu[:k]), fit_fn(pt[k:], pu[k:])
                    sl, sr = _rsig(cam, fl, pt[:k], pu[:k]), _rsig(cam, fr, pt[k:], pu[k:])
                    vl = fl.state([th])[1][0]
                    vr = fr.state([th])[1][0]
                    # an impact sound inside an arc is a strong hint by itself: far down the
                    # line of sight the image path may not show the event at all. A split
                    # that turns out to be nothing is undone by the event test later
                    # (both sides agree -> no event).
                    score = sig_all / max(sl, sr) + float(np.linalg.norm(vl - vr)) / 10.0
                    if True:
                        if best is None or score > best[0]:
                            best = (score, k, th)
                if best:
                    _, k, th = best
                    new += [p for p in ((pt[:k], pu[:k]), (pt[k:], pu[k:])) if len(p[0]) >= cfg.min_points]
                    changed = True
                    if log:
                        log(f"  impact sound splits an arc at t={th:.3f}s")
                else:
                    new.append((pt, pu))
            pieces = new
        out += [(pt, pu, None) for pt, pu in pieces]
    return out


def _rsig(cam, f, tt, uu):
    r = np.linalg.norm(cam.project(f.state(tt)[0]) - uu, axis=1)
    return max(1.4826 * float(np.median(r)), 0.3)


def analyze(cam: Camera, t: np.ndarray, uv: np.ndarray, run_id: np.ndarray | None = None,
            cfg: AnalysisConfig | None = None, audio_onsets: np.ndarray | None = None,
            candidates: tuple[np.ndarray, list] | None = None, log=print) -> dict:
    """t, uv: detected ball samples (undistorted px), sorted by time.
    run_id: tracker run index per sample (boundaries become split candidates)."""
    cfg = cfg or AnalysisConfig()
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    n = len(t)
    if run_id is None:
        run_id = np.zeros(n, int)
    aud = np.asarray(audio_onsets if audio_onsets is not None else [], float)

    # ---- 1. greedy ballistic-arc segmentation ------------------------------------
    fc0 = FitConfig(sigma_px=cfg.sigma_px)

    def fit_fn(tt, uu, init=None):
        return fit_segment(cam, tt, uu, fc0, init=init, t_ref=float(tt[0]))

    seg_kw = dict(seed=cfg.seed_points, block=cfg.block_points, break_px=cfg.break_px)
    ext_kw = dict(max_miss=cfg.extend_max_miss, refit_every=cfg.extend_refit_every)
    arcs = [(a, b) for a, b in segment_by_arcs(cam, t, uv, fit_fn, log=log, **seg_kw)
            if b - a >= cfg.min_points]
    if candidates is not None and arcs:
        # re-collect samples along each arc from all raw candidates, then rebuild arrays
        ext = extend_arcs(cam, [(t[a:b], uv[a:b], fit_fn(t[a:b], uv[a:b])) for a, b in arcs],
                          candidates[0], candidates[1], fit_fn, thr_px=cfg.break_px + 1,
                          image_size=cam.image_size, **ext_kw)
        n_before = sum(b - a for a, b in arcs)
        ext = fill_gaps(cam, ext, candidates[0], candidates[1], fit_fn, log=log, min_len=cfg.fill_min_len,
                        thr_px=cfg.break_px + 1, image_size=cam.image_size, **ext_kw)
        # an extended arc may now run a few frames past an event: re-split each arc
        resplit = []
        for et, eu, ef in ext:
            for a, b in segment_by_arcs(cam, et, eu, fit_fn, **seg_kw):
                if b - a >= cfg.min_points:
                    resplit.append((et[a:b], eu[a:b], None))
        ext = _audio_splits(cam, resplit, aud, fit_fn, cfg, log) if len(aud) else resplit
        if not ext:     # nothing survived re-splitting (e.g. only short fragments)
            return {"segments": [], "events": [], "shots": [], "unreliable_segments": []}
        t = np.concatenate([e[0] for e in ext])
        uv = np.concatenate([e[1] for e in ext])
        edges = np.cumsum([0] + [len(e[0]) for e in ext])
        arcs = list(zip(edges[:-1], edges[1:]))
        log(f"  arcs re-collected from raw candidates: {n_before} -> {len(t)} samples")

    segs: list[Segment] = []
    for a, b in arcs:
        s = Segment(int(a), int(b))
        s.fit = fit_fn(t[a:b], uv[a:b])
        s.start = {"type": "boundary"}
        s.end = {"type": "boundary"}
        segs.append(s)

    # ---- 2. merge neighbours that one arc explains (detection glitches split arcs) --
    def sigma_of(f, a, b):
        P, _ = f.state(t[a:b])
        r = np.linalg.norm(cam.project(P) - uv[a:b], axis=1)
        return max(1.4826 * float(np.median(r)), 0.3)

    changed = True
    while changed and len(segs) > 1:
        changed = False
        for j in range(len(segs) - 1):
            A, B = segs[j], segs[j + 1]
            if t[B.i0] - t[A.i1 - 1] > cfg.merge_max_gap_s:
                continue
            f = fit_fn(t[A.i0:B.i1], uv[A.i0:B.i1])
            sa, sb = sigma_of(A.fit, A.i0, A.i1), sigma_of(B.fit, B.i0, B.i1)
            P, _ = f.state(t[A.i0:B.i1])
            r = np.linalg.norm(cam.project(P) - uv[A.i0:B.i1], axis=1)
            nA = A.i1 - A.i0
            ok = (1.4826 * np.median(r[:nA]) < 1.5 * sa + 0.3 and 1.4826 * np.median(r[nA:]) < 1.5 * sb + 0.3
                  and np.mean(r > max(cfg.break_px, 4 * max(sa, sb))) < 0.1)
            if ok:
                segs[j:j + 2] = [Segment(A.i0, B.i1, f, A.start, B.end)]
                changed = True
                log(f"  merged arcs at t={t[A.i1 - 1]:.3f}s")
                break

    # ---- 3. per-arc outlier rejection (partial occlusion by net / player, merged blobs)
    for S in segs:
        a, b = S.i0, S.i1
        sg = sigma_of(S.fit, a, b)
        P, _ = S.fit.state(t[a:b])
        r = np.linalg.norm(cam.project(P) - uv[a:b], axis=1)
        keep = r <= max(cfg.break_px, 5 * sg)
        if keep.sum() < cfg.min_points:      # the fit explains almost nothing: not a ball arc
            S.reliable = False
            continue
        if keep.sum() < len(keep):
            S.idx = np.arange(a, b)[keep]
            S.fit = fit_fn(t[S.idx], uv[S.idx], init=(S.fit.p, S.fit.v))

    for S in segs:
        if S.i1 - S.i0 < cfg.reliable_points or sigma_of(S.fit, S.i0, S.i1) > 2.5:
            S.reliable = False
    dropped = [S for S in segs if not S.reliable]
    if dropped:
        log(f"  {len(dropped)} unreliable segment(s) ignored: " +
            ", ".join(f"{t[S.i0]:.3f}-{t[S.i1 - 1]:.3f}s" for S in dropped))
    segs = [S for S in segs if S.reliable]

    # ---- 4. classify boundaries + joint fits across each event ---------------------
    events = []
    pairs = {}
    for j in range(len(segs) - 1):
        A, B = segs[j], segs[j + 1]
        t_lo, t_hi = t[A.i1 - 1], t[B.i0]
        if t_hi - t_lo > cfg.max_pair_gap_s:
            continue            # too far apart to join; an unseen hit is inferred from audio later
        tk = _closest_time(A.fit, B.fit, t_lo - 0.01, t_hi + 0.01)
        pa, va = A.fit.state([tk])
        pb, vb = B.fit.state([tk])
        pa, va, pb, vb = pa[0], va[0], pb[0], vb[0]
        zk = min(pa[2], pb[2])
        if va[2] < 0 < vb[2] and np.sign(va[1]) == np.sign(vb[1]) and zk < cfg.bounce_max_z:
            kind = "bounce"
        elif np.sign(va[1]) != np.sign(vb[1]) and max(abs(va[1]), abs(vb[1])) > 3.0:
            kind = "hit"
        elif np.linalg.norm(vb - va) > 8.0:
            kind = "hit"
        else:
            kind = "unknown"
        ev = {"type": kind, "t": float(tk), "seg_before": j, "seg_after": j + 1, "gap_s": float(t_hi - t_lo)}
        t_fixed = None
        if kind in ("hit", "unknown") and len(aud):
            # sound arrives later by distance / c. A hit far down the line of sight barely
            # kinks the image path, so the image boundary can be late: search a wider window
            def contact_time(ta):
                # contact time such that contact + distance(contact point)/c = sound arrival,
                # with the contact point taken on the incoming arc A
                th = ta
                for _ in range(4):
                    d = np.linalg.norm(A.fit.state([th])[0][0] - cam.center)
                    th = ta - min(d, 40.0) / SPEED_OF_SOUND
                return th
            near = aud[(aud > t_lo - cfg.audio_lookback_s) & (aud < t_hi + cfg.audio_window_s + 0.12)]
            cand = np.array([contact_time(ta) for ta in near])
            m = (cand > t_lo - cfg.audio_lookback_s) & (cand < t_hi + cfg.audio_window_s)
            # the contact must be a plausible racket position on the outgoing arc B
            # (rules out the sound of a bounce hidden in the same gap)
            for q in np.nonzero(m)[0]:
                ok_q = False
                for F in (A.fit, B.fit):
                    pq = F.state([cand[q]])[0][0]
                    ok_q |= bool(0.1 < pq[2] < 4.0 and abs(pq[1]) < 16.0)
                m[q] = ok_q
            if m.any():
                q = int(np.nonzero(m)[0][np.argmin(np.abs(cand[m] - tk))]) if t_hi - t_lo < 0.06 \
                    else int(np.nonzero(m)[0][-1])
                t_fixed = float(cand[q])
                delay = float(near[q] - t_fixed)
                ev["audio_t"] = t_fixed
                ev["audio_delay_s"] = float(delay)
                if kind == "unknown" and np.linalg.norm(vb - va) > 5.0:
                    kind = ev["type"] = "hit"
                k = int(np.searchsorted(t, t_fixed - 0.002))
                if k < A.i1 and k - A.i0 >= cfg.min_points:
                    # samples after the hit sound belong to the next arc
                    contiguous = A.i1 == B.i0
                    k2 = int(np.searchsorted(t, t_fixed + 0.002))
                    A.i1, A.idx = k, None
                    if contiguous:
                        B.i0, B.idx = k2, None
                    A.fit = fit_fn(t[A.i0:A.i1], uv[A.i0:A.i1])
                    B.fit = fit_fn(t[B.i0:B.i1], uv[B.i0:B.i1])
                    log(f"  hit sound moved an arc boundary back to t={t_fixed:.3f}s")
        if kind == "hit" and t_hi - t_lo > cfg.max_hit_join_gap_s:
            # too long unseen around the hit (a bounce may hide in the gap): no joint fit
            th = t_fixed if t_fixed is not None else tk
            pb_, vb_ = B.fit.state([th])
            ev.update({"t": float(th), "xyz": pb_[0].tolist(), "joined": False,
                       "speed_after_kmh": float(np.linalg.norm(vb_[0]) * 3.6)})
            events.append(ev)
            A.end = ev
            B.start = ev
            continue
        if kind in ("bounce", "hit"):
            fc = FitConfig(sigma_px=cfg.sigma_px, fit_spin=cfg.fit_spin)
            ia, ib = A.ix(), B.ix()
            pr = fit_pair(cam, t[ia], uv[ia], t[ib], uv[ib], kind, tk,
                          A.fit, B.fit, fc, t_event_fixed=t_fixed)
            pairs[j] = pr
            if pr.rms_px < 3 * max(A.fit.rms_px, B.fit.rms_px, 0.5):
                # the joined fits share depth information: use them from here on (the next
                # event's audio-delay and plausibility checks rely on them)
                A.fit, B.fit = pr.fit_a, pr.fit_b
            ev["t"] = pr.t_event
            ev["xyz"] = pr.p_event.tolist()
            ev["join_gap_m"] = pr.gap_m
            ev["pair_rms_px"] = pr.rms_px
            ev["v_before"] = pr.v_in.tolist()
            ev["v_after"] = pr.v_out.tolist()
            ev["speed_before_kmh"] = float(np.linalg.norm(pr.v_in) * 3.6)
            ev["speed_after_kmh"] = float(np.linalg.norm(pr.v_out) * 3.6)
            if kind == "bounce":
                uvb = cam.project(pr.p_event[None])
                ev["ground_backprojection"] = cam.backproject_to_plane(uvb, BALL_RADIUS)[0, :2].tolist()
        else:
            ev["xyz"] = (0.5 * (pa + pb)).tolist()
        events.append(ev)
        A.end = ev
        B.start = ev

    # ---- 5. final per-segment fits (spin) anchored at the bounce points ------------
    priors: dict[int, list[PositionPrior]] = {j: [] for j in range(len(segs))}
    for ev in events:
        if ev["type"] == "bounce":
            pr = PositionPrior(ev["t"], np.array(ev["xyz"]), np.array([0.02, 0.02, 0.005]))
            priors[ev["seg_before"]].append(pr)
            priors[ev["seg_after"]].append(pr)
    for j, S in enumerate(segs):
        ii = S.ix()
        S.fit = _fit(cam, t[ii], uv[ii], cfg, priors=priors[j])
        if cfg.fit_g_check and len(ii) >= 40:
            fg = _fit(cam, t[ii], uv[ii], cfg, priors=priors[j], spin=False, fit_g=True)
            S.fit.extra["g_free"] = fg.g
    for ev in events:
        if ev["type"] == "hit":
            B = segs[ev["seg_after"]]
            pb, vb = B.fit.state([ev["t"]])
            ev["speed_after_kmh"] = float(np.linalg.norm(vb[0]) * 3.6)

    # ---- 6. bounce just after an arc ends (ball left the frame / hidden at contact) --
    for j, S in enumerate(segs):
        nxt = segs[j + 1] if j + 1 < len(segs) else None
        if S.end.get("type") == "bounce" or (S.end.get("type") == "hit" and S.end.get("joined", True)):
            continue
        t_end = float(t[S.i1 - 1])
        if nxt is not None and t[nxt.i0] - t_end < 0.05:
            continue
        t_stop = t_end + cfg.max_bounce_extrap_s
        if S.end.get("type") == "hit":
            t_stop = min(t_stop, S.end["t"])
        grid = np.linspace(t_end, t_stop, 200)
        P, V = S.fit.state(grid)
        k = np.nonzero((P[:-1, 2] > BALL_RADIUS) & (P[1:, 2] <= BALL_RADIUS) & (V[1:, 2] < 0))[0]
        if not len(k):
            continue
        k = int(k[0])
        f = (P[k, 2] - BALL_RADIUS) / (P[k, 2] - P[k + 1, 2])
        tb = float(grid[k] + f * (grid[k + 1] - grid[k]))
        pb = P[k] + f * (P[k + 1] - P[k])
        vb = V[k]
        ev = {"type": "bounce", "t": tb, "xyz": pb.tolist(), "seg_before": j, "seg_after": None,
              "extrapolated": True, "extrapolated_s": tb - t_end, "v_before": vb.tolist(),
              "speed_before_kmh": float(np.linalg.norm(vb) * 3.6), "speed_after_kmh": None}
        events.append(ev)
        if S.end.get("type") != "hit":
            S.end = ev
        log(f"  bounce extrapolated {1000 * (tb - t_end):.0f} ms past the last sample at t={t_end:.3f}s")
    events.sort(key=lambda e: e["t"])

    for j, S in enumerate(segs):
        P, V = S.fit.state(t[S.ix()])
        sp = np.linalg.norm(V, axis=1)
        S.toss = bool(sp.max() < cfg.toss_max_speed and np.abs(V[:, 1]).max() < 3.0)
        if S.start.get("type") not in ("boundary", "track_start"):
            continue
        t_first = float(t[S.i0])
        S.start = {"type": "first_seen", "t": t_first, "xyz": P[0].tolist(),
                   "speed_kmh": float(sp[0] * 3.6), "toss": S.toss}
        if S.toss:
            continue
        # the hit itself was not seen (ball hidden by the player / in the racket):
        # a hit sound shortly before lets us extrapolate the arc back to the contact
        t_prev = float(t[segs[j - 1].i1 - 1]) if j > 0 else -np.inf
        for ta in sorted(aud[(aud < t_first + 0.1) & (aud > max(t_first - cfg.max_hit_extrap_s, t_prev))], reverse=True):
            th = ta
            for _ in range(4):
                ph, _ = S.fit.state([th])
                th = ta - np.linalg.norm(ph[0] - cam.center) / SPEED_OF_SOUND
            ph, vh = S.fit.state([th])
            ph, vh = ph[0], vh[0]
            if (t_prev < th < t_first and 0.0 < ph[2] < 3.5 and abs(ph[0]) < 8 and 8 < abs(ph[1]) < 16
                    and ph[1] * vh[1] < 0):          # the hitter is on the side the ball comes from
                ev = {"type": "hit", "t": float(th), "xyz": ph.tolist(), "seg_before": None, "seg_after": j,
                      "audio_t": float(th), "inferred_from_audio": True, "inferred_from": "audio",
                      "extrapolated_s": float(t_first - th),
                      "speed_after_kmh": float(np.linalg.norm(vh) * 3.6)}
                events.append(ev)
                S.start = ev
                break
        else:
            # no usable hit sound: extrapolate back to the baseline of the half the ball
            # comes from (players hit within ~1-2 m of it; see build_shots for the error)
            v0 = V[0]
            y_hit = -np.sign(v0[1]) * cfg.baseline_extrap_y
            if abs(v0[1]) > 3.0 and np.sign(y_hit) * P[0][1] < cfg.baseline_extrap_y:
                ts = np.linspace(t_first, max(t_first - cfg.max_baseline_extrap_s, t_prev), 300)
                Pb, Vb = S.fit.state(ts)
                k = np.nonzero(np.sign(y_hit) * Pb[:, 1] >= cfg.baseline_extrap_y)[0]
                if len(k) and 0.0 < Pb[k[0], 2] < 3.5 and abs(Pb[k[0], 0]) < 8:
                    k = int(k[0])
                    ev = {"type": "hit", "t": float(ts[k]), "xyz": Pb[k].tolist(), "seg_before": None,
                          "seg_after": j, "inferred_from": "baseline",
                          "extrapolated_s": float(t_first - ts[k]),
                          "speed_after_kmh": float(np.linalg.norm(Vb[k]) * 3.6)}
                    events.append(ev)
                    S.start = ev
    events.sort(key=lambda e: e["t"])

    shots = build_shots(cam, t, segs, events, cfg.max_speed_kmh)
    return {"segments": [_seg_summary(S, t) for S in segs], "events": events, "shots": shots,
            "unreliable_segments": [(float(t[S.i0]), float(t[S.i1 - 1])) for S in dropped]}


def _seg_summary(S: Segment, t):
    f = S.fit
    p0, v0 = f.state([t[S.i0]])
    p1, v1 = f.state([t[S.i1 - 1]])
    d = {"t0": float(t[S.i0]), "t1": float(t[S.i1 - 1]), "n_obs": f.n_obs, "rms_px": f.rms_px,
         "p_start": p0[0].tolist(), "v_start": v0[0].tolist(), "p_end": p1[0].tolist(), "v_end": v1[0].tolist(),
         "speed_start_kmh": float(np.linalg.norm(v0[0]) * 3.6),
         "speed_end_kmh": float(np.linalg.norm(v1[0]) * 3.6),
         "spin_c": None if f.c is None else f.c.tolist(),
         "start_type": S.start.get("type"), "end_type": S.end.get("type"),
         "path_t": np.linspace(t[S.i0], t[S.i1 - 1], 40).tolist()}
    d["path_xyz"] = f.state(d["path_t"])[0].tolist()
    if "g_free" in f.extra:
        d["g_free_fit"] = f.extra["g_free"]
    return d


def build_shots(cam, t, segs, events, max_speed_kmh=150.0):
    """A shot starts at a hit (or at the first seen sample) and runs to the next hit."""
    shots = []
    starts = []
    for j, S in enumerate(segs):
        if S.start.get("type") == "first_seen" and not S.start.get("toss"):
            p0, v0 = S.fit.state([S.start["t"]])
            if p0[0][2] < 0.6 and v0[0][2] > 0 and abs(p0[0][1]) < 10:
                continue        # first seen rising off the court: the rebound of a bounce, not a shot
            starts.append((j, S.start["t"], "first_seen"))
    for ev in events:
        if ev["type"] == "hit":
            how = {"audio": "hit_inferred", "baseline": "hit_extrapolated"}.get(ev.get("inferred_from"), "hit")
            starts.append((ev["seg_after"], ev["t"], how))
    starts.sort(key=lambda x: x[1])
    for k, (j0, th, how) in enumerate(starts):
        j_end = starts[k + 1][0] if k + 1 < len(starts) else len(segs)
        S0 = segs[j0]
        p, v = S0.fit.state([th])
        p, v = p[0], v[0]
        sig = S0.fit.speed_sigma_at(th)
        if sig is not None:      # add a 2 % model floor (spin / drag model, calibration)
            sig = float(np.hypot(sig, 0.02 * np.linalg.norm(v)))
            if how == "hit_extrapolated":   # contact point +-1.5 m along the path; dv/ds = -k v
                sig = float(np.hypot(sig, 1.5 * K_DEFAULT * np.linalg.norm(v)))
        shot = {"t_start": float(th), "start": how, "hit_xyz": p.tolist(),
                "speed_kmh": float(np.linalg.norm(v) * 3.6),
                "speed_sigma_kmh": None if sig is None else float(sig * 3.6),
                "hitter": "near" if p[1] < 0 else "far",
                "direction": "outgoing" if v[1] > 0 else "incoming",
                "bounces": [], "segments": list(range(j0, j_end))}
        is_serve = how in ("hit", "hit_inferred") and p[2] > 2.0 and abs(p[1]) > 10.0
        shot["serve"] = bool(is_serve)
        serve_box = None
        if is_serve:
            if p[1] < 0:
                serve_box = "far_deuce" if p[0] > 0 else "far_ad"
            else:
                serve_box = "near_deuce" if p[0] < 0 else "near_ad"
            shot["serve_box"] = serve_box
        # net clearance
        for j in range(j0, j_end):
            f = segs[j].fit
            ts = np.linspace(t[segs[j].i0], t[segs[j].i1 - 1], 400)
            P, _ = f.state(ts)
            cross = np.nonzero(np.diff(np.sign(P[:, 1])))[0]
            if len(cross):
                q = P[cross[0]]
                shot["net_clearance_m"] = float(q[2] - net_height_at(q[0]))
        first = True
        for ev in events:
            if ev["type"] == "bounce" and j0 <= ev["seg_before"] < j_end:
                x, y = ev["xyz"][0], ev["xyz"][1]
                call = line_call(x, y, serve_box=serve_box if first else None)
                b = {"t": ev["t"], "x": x, "y": y, "half": "near" if y < 0 else "far",
                     "call": call.verdict, "margin_m": call.margin_m, "region": call.region,
                     "confidence": ("extrapolated %.0f ms past the last seen frame" % (1000 * ev["extrapolated_s"])
                                    if ev.get("extrapolated") else
                                    "high" if y < 0 else "low (far half, seen through the net)"),
                     "ground_backprojection": ev.get("ground_backprojection"),
                     "speed_before_kmh": ev["speed_before_kmh"], "speed_after_kmh": ev["speed_after_kmh"]}
                shot["bounces"].append(b)
                first = False
        # a contact point outside the court surroundings or an absurd speed means the
        # monocular fit went wrong (too few samples / wrong ball): keep it out of the summary
        shot["plausible"] = bool(abs(p[0]) < 9 and abs(p[1]) < 18 and -0.2 < p[2] < 4
                                 and 10 < shot["speed_kmh"] < max_speed_kmh
                                 and (sig is None or sig * 3.6 < 0.4 * shot["speed_kmh"]))
        shots.append(shot)
    return shots
