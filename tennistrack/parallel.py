"""Run the 3-D analysis piece by piece on several CPU cores.

A long clip is first cut wherever the tracked ball is missing for more than `gap_s`
seconds (between rallies, ball out of view); `gap_s` is larger than the longest gap the
analysis can bridge (fill_gaps, max_gap_s=0.8), so nothing spans such a cut.
Pieces longer than `max_core_s` (continuous practice, ball always in view) are split
further into cores of `max_core_s`, each analysed with `overlap_s` of extra context on
both sides; only segments / events / shots that start inside a core are kept, so the
pieces do not double count. Ball arcs last < 2 s, so 2 s of context covers them.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .analysis import analyze


def split_chunks(t: np.ndarray, gap_s: float = 1.5) -> list[tuple[int, int]]:
    if len(t) == 0:
        return []
    cut = np.nonzero(np.diff(t) > gap_s)[0] + 1
    edges = [0, *cut.tolist(), len(t)]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:])]


def plan_windows(t, gap_s=1.5, max_core_s=10.0, overlap_s=2.0):
    """-> list of (core_lo, core_hi, win_lo, win_hi) in seconds."""
    out = []
    for a, b in split_chunks(t, gap_s):
        t0, t1 = float(t[a]), float(t[b - 1])
        n = max(1, int(np.ceil((t1 - t0) / max_core_s)))
        cuts = np.linspace(t0, t1, n + 1)
        for i in range(n):
            # outer edges reach half way into the gap: arcs extended from raw candidates
            # may start slightly before the first tracked sample
            core_lo = t0 - gap_s / 2 if i == 0 else cuts[i]
            core_hi = t1 + gap_s / 2 if i == n - 1 else cuts[i + 1]
            out.append((core_lo, core_hi,
                        t0 - 1e-9 if i == 0 else max(t0, core_lo - overlap_s),
                        t1 + 1e-9 if i == n - 1 else min(t1, core_hi + overlap_s)))
    return out


def _job(args):
    cam, t, uv, rid, cfg, aud, cand, min_points = args
    logs = []
    if len(t) < min_points:
        return {"segments": [], "events": [], "shots": [], "unreliable_segments": []}, logs
    try:
        res = analyze(cam, t, uv, rid, cfg, aud, candidates=cand, log=lambda *a: logs.append(" ".join(map(str, a))))
    except Exception as e:  # one bad piece must not lose the whole clip
        logs.append(f"  !! analysis failed for {t[0]:.2f}-{t[-1]:.2f}s: {type(e).__name__}: {e}")
        res = {"segments": [], "events": [], "shots": [], "unreliable_segments": [], "failed": True}
    return res, logs


def analyze_parallel(cam, t, uv, run_id=None, cfg=None, audio_onsets=None, candidates=None,
                     workers: int | None = None, gap_s: float = 1.5, max_core_s: float = 10.0,
                     overlap_s: float = 2.0, margin_s: float = 0.5, log=print) -> dict:
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    run_id = np.zeros(len(t), int) if run_id is None else np.asarray(run_id)
    aud = np.asarray(audio_onsets if audio_onsets is not None else [], float)
    wins = plan_windows(t, gap_s, max_core_s, overlap_s)
    jobs = []
    for core_lo, core_hi, w_lo, w_hi in wins:
        m = (t >= w_lo) & (t <= w_hi)
        lo, hi = w_lo - margin_s, w_hi + margin_s
        cand = None
        if candidates is not None:
            ct, cu = candidates
            ci = np.nonzero((ct >= lo) & (ct <= hi))[0]
            cand = (ct[ci], [cu[i] for i in ci])
        jobs.append((cam, t[m], uv[m], run_id[m], cfg, aud[(aud >= lo) & (aud <= hi)], cand, 10))
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    log(f"  {len(wins)} pieces on {min(workers, len(jobs))} processes")
    if workers == 1 or len(jobs) <= 1:
        outs = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_job, jobs))

    merged = {"segments": [], "events": [], "shots": [], "unreliable_segments": []}
    for (core_lo, core_hi, _, _), (res, logs) in zip(wins, outs):
        for line in logs:
            log(line)

        def inside(x):
            return core_lo <= x < core_hi
        remap = {}
        for j, sg in enumerate(res["segments"]):
            if inside(sg["t0"]):
                remap[j] = len(merged["segments"])
                merged["segments"].append(sg)
        for ev in res["events"]:
            if not inside(ev["t"]):
                continue
            ev = dict(ev)
            for key in ("seg_before", "seg_after"):
                if ev.get(key) is not None:
                    ev[key] = remap.get(ev[key])
            merged["events"].append(ev)
        for sh in res["shots"]:
            if not inside(sh["t_start"]):
                continue
            sh = dict(sh)
            sh["segments"] = [remap[j] for j in sh["segments"] if j in remap]
            merged["shots"].append(sh)
        merged["unreliable_segments"] += [u for u in res.get("unreliable_segments", []) if inside(u[0])]
    merged["events"].sort(key=lambda e: e["t"])
    merged["shots"].sort(key=lambda s: s["t_start"])
    return merged


def _merge(pieces, log):
    """pieces: list of ((core_lo, core_hi), (res, logs)) -> merged result dict."""
    merged = {"segments": [], "events": [], "shots": [], "unreliable_segments": [], "failed_pieces": 0}
    for (core_lo, core_hi), (res, logs) in pieces:
        for line in logs:
            log(line)
        merged["failed_pieces"] += int(bool(res.get("failed")))

        def inside(x):
            return core_lo <= x < core_hi
        remap = {}
        for j, sg in enumerate(res["segments"]):
            if inside(sg["t0"]):
                remap[j] = len(merged["segments"])
                merged["segments"].append(sg)
        for ev in res["events"]:
            if not inside(ev["t"]):
                continue
            ev = dict(ev)
            for key in ("seg_before", "seg_after"):
                if ev.get(key) is not None:
                    ev[key] = remap.get(ev[key])
            merged["events"].append(ev)
        for sh in res["shots"]:
            if not inside(sh["t_start"]):
                continue
            sh = dict(sh)
            sh["segments"] = [remap[j] for j in sh["segments"] if j in remap]
            merged["shots"].append(sh)
        merged["unreliable_segments"] += [u for u in res.get("unreliable_segments", []) if inside(u[0])]
    merged["events"].sort(key=lambda e: e["t"])
    merged["shots"].sort(key=lambda s: s["t_start"])
    return merged


def analyze_runs(cam, t, uv, run_id, cfg=None, audio_onsets=None, candidates=None,
                 workers: int | None = None, margin_s: float = 0.3, log=print) -> dict:
    """Multi-ball mode: each run (one moving ball, see tracking.moving_ball_runs) is
    analysed on its own; runs may overlap in time. Raw candidates are limited to the
    run's time window, and an arc can only grow through candidates its own 3-D fit
    predicts, so other balls are not picked up."""
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    run_id = np.asarray(run_id)
    aud = np.asarray(audio_onsets if audio_onsets is not None else [], float)
    jobs, cores = [], []
    for rid in np.unique(run_id):
        m = np.nonzero(run_id == rid)[0]
        m = m[np.argsort(t[m], kind="stable")]
        lo, hi = t[m[0]] - margin_s, t[m[-1]] + margin_s
        cand = None
        if candidates is not None:
            ct, cu = candidates
            ci = np.nonzero((ct >= lo) & (ct <= hi))[0]
            cand = (ct[ci], [cu[i] for i in ci])
        # hit sounds up to max_hit_extrap_s before the ball is first seen (hitter hidden)
        a_lo = t[m[0]] - (cfg.max_hit_extrap_s if cfg else 1.0) - 0.1
        jobs.append((cam, t[m], uv[m], run_id[m], cfg, aud[(aud >= a_lo) & (aud <= hi)], cand,
                     cfg.min_points if cfg else 10))
        cores.append((-np.inf, np.inf))
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    log(f"  multi-ball: {len(jobs)} moving-ball runs on {min(workers, max(len(jobs), 1))} processes")
    if workers == 1 or len(jobs) <= 1:
        outs = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_job, jobs))
    return _merge(list(zip(cores, outs)), log)
