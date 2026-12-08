"""Split an image-space ball trajectory into smooth pieces at kinks (hits / bounces).

A kink at sample i shows as a jump in image velocity: two local quadratic fits (left of
i, right of i) explain the data much better than one quadratic across i. Candidates are
liberal on purpose; the 3-D fitter later merges pieces that one ballistic arc explains.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _polyfit_rss(t, y, deg=2):
    tt = t - t.mean()
    A = np.vander(tt, deg + 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    return float((r ** 2).sum()), coef, t.mean()


def _polyval(coef, tc, t):
    return np.vander(np.atleast_1d(t) - tc, len(coef)) @ coef


def kink_scores(t, uv, w=7, sigma_px=1.0):
    """Score per split position i (split between i-1 and i). Chi^2-like, ~6 under no kink."""
    n = len(t)
    s = np.zeros(n)
    for i in range(w, n - w + 1):
        L = slice(i - w, i)
        Rr = slice(i, i + w)
        J = slice(i - w, i + w)
        tot = 0.0
        for ax in range(2):
            sj, _, _ = _polyfit_rss(t[J], uv[J, ax])
            sl, _, _ = _polyfit_rss(t[L], uv[L, ax])
            sr, _, _ = _polyfit_rss(t[Rr], uv[Rr, ax])
            tot += sj - sl - sr
        # normalise by the local speed scale too: perspective makes fast near-camera
        # balls slightly non-quadratic, which should not look like a kink.
        s[i] = tot / sigma_px ** 2
    return s


@dataclass
class Kink:
    index: int            # first sample of the right piece
    t: float              # refined kink time
    uv: np.ndarray        # image position at the kink (intersection of the two local fits)
    score: float


def refine_kink(t, uv, i, w=7):
    L = slice(max(i - w, 0), i)
    R = slice(i, min(i + w, len(t)))
    cl, cr = [], []
    for ax in range(2):
        _, a, ta = _polyfit_rss(t[L], uv[L, ax])
        _, b, tb = _polyfit_rss(t[R], uv[R, ax])
        cl.append((a, ta))
        cr.append((b, tb))
    lo = t[max(i - 2, 0)]
    hi = t[min(i + 1, len(t) - 1)]
    grid = np.linspace(lo, hi, 200)
    dl = np.stack([_polyval(a, ta, grid) for a, ta in cl], 1)
    dr = np.stack([_polyval(b, tb, grid) for b, tb in cr], 1)
    j = int(np.argmin(np.linalg.norm(dl - dr, axis=1)))
    return float(grid[j]), 0.5 * (dl[j] + dr[j])


def find_kinks(t, uv, w=7, sigma_px=1.0, thresh=60.0):
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    if len(t) < 2 * w + 1:
        return []
    s = kink_scores(t, uv, w, sigma_px)
    out = []
    order = np.argsort(-s)
    taken = np.zeros(len(t), bool)
    for i in order:
        if s[i] < thresh:
            break
        if taken[max(i - w, 0): i + w].any():
            continue
        taken[i] = True
        tk, uvk = refine_kink(t, uv, int(i), w)
        out.append(Kink(int(i), tk, uvk, float(s[i])))
    out.sort(key=lambda k: k.index)
    return out


def split_runs_by_gap(t, max_gap_s=0.06):
    """Index ranges [a,b) with no time gap larger than max_gap_s."""
    if len(t) == 0:
        return []
    cut = np.nonzero(np.diff(t) > max_gap_s)[0] + 1
    edges = [0, *cut.tolist(), len(t)]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _robust_sigma(r):
    return float(1.4826 * np.median(np.abs(r))) if len(r) else 0.0


def segment_by_arcs(cam, t, uv, fit_fn, seed=14, block=6, break_px=3.0, max_gap_s=0.25,
                    seed_rms_px=2.5, log=None):
    """Greedy segmentation into ballistic arcs.

    Grow an arc block by block; before adding a block, predict it with the current fit.
    If the prediction misses by more than max(break_px, 4 sigma) (median over the rest of
    the block) the arc ends at the first sample that misses. After adding a block, the
    refit must not degrade the residuals of the samples already in the arc (a monocular
    arc is flexible enough to slowly "absorb" a hit along the line of sight otherwise).
    Finally trailing samples that the arc does not explain are trimmed.

    A bounce close to the camera barely kinks the 2-D path but makes the extrapolated 3-D
    arc dive under the court within a few frames, so this catches events an image-kink
    test misses, while single bad detections (median) do not split arcs.

    fit_fn(t, uv, init=None) -> FitResult (drag-only is fine here).
    Returns list of (i0, i1) index ranges (i1 exclusive).
    """
    n = len(t)
    out = []
    i = 0

    def resid(f, a, b):
        P, _ = f.state(t[a:b])
        return np.linalg.norm(cam.project(P) - uv[a:b], axis=1)

    while i < n - seed:
        a, b = i, i + seed
        if np.any(np.diff(t[a:b]) > max_gap_s):
            i += 1
            continue
        f = fit_fn(t[a:b], uv[a:b])
        r0 = resid(f, a, b)
        if np.sqrt(np.mean(r0 ** 2)) > seed_rms_px:
            i += 2
            continue
        sig = max(_robust_sigma(r0), 0.3)
        while b < n:
            if t[b] - t[b - 1] > max_gap_s:
                break
            c = min(b + block, n)
            r = resid(f, b, c)
            thr = max(break_px, 4 * sig)
            bad = r > thr
            stop = None
            for k in range(len(r)):
                if bad[k] and np.median(r[k:]) > thr and (len(r) - k >= 3 or c == n):
                    stop = b + k
                    break
            if stop is not None:
                b = stop
                break
            f2 = fit_fn(t[a:c], uv[a:c], init=(f.p, f.v))
            r_old = resid(f2, a, b)
            if _robust_sigma(r_old) > 1.5 * sig + 0.3:
                break                       # the new block bends the arc: event at b
            f = f2
            sig = max(_robust_sigma(resid(f, a, c)), 0.3)
            b = c
        # trim trailing samples the arc does not explain
        r = resid(f, a, b)
        thr = max(break_px, 4 * sig)
        while b - a > seed and r[b - a - 1] > thr:
            b -= 1
        out.append((a, b))
        if log:
            log(f"  arc {t[a]:.3f}-{t[b - 1]:.3f}s n={b - a} sigma={sig:.2f}px")
        i = b
    return out


def extend_arcs(cam, arcs, cand_t, cand_uv, fit_fn, thr_px=4.0, max_miss=30, refit_every=6,
                max_extrap_s=0.6, image_size=None):
    """Grow each arc forwards / backwards through the *raw* candidate detections.

    arcs: list of (t, uv, fit) sorted by time. cand_t: frame times; cand_uv: list of (k,2)
    arrays of undistorted candidate positions per frame (all detector candidates, not only
    the ones the 2-D tracker kept). An arc only grows into time not covered by its
    neighbours, picks the candidate nearest to its prediction (within thr_px, widened by
    the fit's residual level) and stops after max_miss frames without one. This recovers
    ball samples the 2-D tracker lost to a distractor (e.g. a player's head) or skipped
    while the ball was behind the net.
    """
    cand_t = np.asarray(cand_t)
    out = []
    for j, (t, uv, f) in enumerate(arcs):
        t, uv = list(t), [np.asarray(x) for x in uv]
        lo = arcs[j - 1][0][-1] if j > 0 else t[0] - max_extrap_s
        hi = arcs[j + 1][0][0] if j + 1 < len(arcs) else t[-1] + max_extrap_s
        sig = max(_robust_sigma(np.linalg.norm(cam.project(f.state(np.array(t))[0]) - np.array(uv), axis=1)), 0.3)
        thr = max(thr_px, 4 * sig)
        for direction in (1, -1):
            if direction == 1:
                frames = np.nonzero((cand_t > t[-1]) & (cand_t < hi))[0]
            else:
                frames = np.nonzero((cand_t < t[0]) & (cand_t > lo))[0][::-1]
            miss = added = 0
            t_last = t[-1] if direction == 1 else t[0]
            for fi in frames:
                c = cand_uv[fi]
                if len(c) == 0:
                    miss += 1
                else:
                    p = cam.project(f.state([cand_t[fi]])[0])[0]
                    if image_size is not None and not (0 <= p[0] < image_size[0] and 0 <= p[1] < image_size[1]):
                        break
                    d = np.linalg.norm(c - p, axis=1)
                    k = int(np.argmin(d))
                    # extrapolation uncertainty grows with the time since the last match
                    if d[k] <= thr + 300.0 * abs(cand_t[fi] - t_last):
                        if direction == 1:
                            t.append(float(cand_t[fi]))
                            uv.append(c[k])
                        else:
                            t.insert(0, float(cand_t[fi]))
                            uv.insert(0, c[k])
                        miss = 0
                        added += 1
                        t_last = float(cand_t[fi])
                        if added % refit_every == 0:
                            f = fit_fn(np.array(t), np.array(uv), init=None)
                    else:
                        miss += 1
                if miss > max_miss:
                    break
            if added:
                f = fit_fn(np.array(t), np.array(uv))
        out.append((np.array(t), np.array(uv), f))
    return out


def _chain(cand_t, cand_uv, frames, start_uv, link_px=14.0, start_px=40.0, max_skip=6):
    """Greedy nearest-neighbour chain through candidates, starting near start_uv."""
    best = []
    starts = []
    for fi in frames[:10]:
        for c in cand_uv[fi]:
            if np.linalg.norm(c - start_uv) <= start_px:
                starts.append((fi, c))
    for fi0, c0 in starts:
        chain = [(fi0, c0)]
        vel = None
        last_fi = fi0
        for fi in frames[frames > fi0]:
            if fi - last_fi > max_skip:
                break
            c = cand_uv[fi]
            if len(c) == 0:
                continue
            pred = chain[-1][1] + (0 if vel is None else vel * (fi - last_fi))
            d = np.linalg.norm(c - pred, axis=1)
            k = int(np.argmin(d))
            if d[k] <= link_px * min(fi - last_fi, 3):
                if vel is not None:
                    vel = 0.5 * vel + 0.5 * (c[k] - chain[-1][1]) / (fi - last_fi)
                else:
                    vel = (c[k] - chain[-1][1]) / (fi - last_fi)
                chain.append((fi, c[k]))
                last_fi = fi
        if len(chain) > len(best):
            best = chain
    return best


def fill_gaps(cam, arcs, cand_t, cand_uv, fit_fn, min_len=10, horizon_s=0.12, max_gap_s=0.8,
              seed_rms_px=2.0, log=None, **ext_kw):
    """After an arc ends (bounce / hit / lost), look for the ball leaving that point in the
    raw candidates and start a new arc there; then grow it with extend_arcs."""
    cand_t = np.asarray(cand_t)
    out = list(arcs)
    j = 0
    while j < len(out):
        t, uv, f = out[j]
        t_next = out[j + 1][0][0] if j + 1 < len(out) else t[-1] + max_gap_s
        if t_next - t[-1] > 0.04:
            frames = np.nonzero((cand_t > t[-1]) & (cand_t < min(t[-1] + horizon_s, t_next)))[0]
            ch = _chain(cand_t, cand_uv, frames, uv[-1])
            if len(ch) >= min_len:
                tt = np.array([cand_t[fi] for fi, _ in ch])
                uu = np.array([c for _, c in ch])
                g = fit_fn(tt, uu)
                r = np.linalg.norm(cam.project(g.state(tt)[0]) - uu, axis=1)
                if np.sqrt(np.mean(r ** 2)) < seed_rms_px:
                    nxt = out[j + 1:j + 2]
                    grown = extend_arcs(cam, [(tt, uu, g)] + nxt, cand_t, cand_uv, fit_fn, **ext_kw)[0]
                    # only keep the forward part (do not reach back over arc j)
                    keep = grown[0] > t[-1]
                    out.insert(j + 1, (grown[0][keep], grown[1][keep], grown[2]))
                    if log:
                        log(f"  new arc from raw candidates after t={t[-1]:.3f}s: "
                            f"{grown[0][keep][0]:.3f}-{grown[0][keep][-1]:.3f}s")
        j += 1
    return out
