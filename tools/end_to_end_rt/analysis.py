"""Timing metrics shared by every end-to-end real-time experiment.

Conventions
  * All times in one record set come from ONE monotonic clock (board CLOCK_MONOTONIC via
    perf_counter, or PC QueryPerformanceCounter via perf_counter). Timestamps from
    different machines are never subtracted here.
  * Latency is measured from the INTENDED release time, not from the actual send time, so a
    late release is charged to the window (no coordinated omission).
  * A window that is dropped, missing, duplicated or out of order is reported; it is never
    silently excluded from a "zero miss" result (see `verdict`).
"""
from __future__ import annotations

import math

import numpy as np

PERIOD_MS = 1024.0 / 50000.0 * 1e3          # 20.48 ms


def percentiles(x_ms, n_min=None):
    """Distribution summary; high percentiles only when the sample supports them
    (p99.9 needs >= 1,000 samples, p99.99 >= 10,000)."""
    x = np.asarray(x_ms, dtype=np.float64)
    x = x[np.isfinite(x)]
    out = {"n": int(x.size)}
    if not x.size:
        return out
    out.update(min=float(x.min()), mean=float(x.mean()), median=float(np.median(x)),
               std=float(x.std(ddof=1)) if x.size > 1 else 0.0, max=float(x.max()))
    for q, need in ((95, 20), (99, 100), (99.9, 1000), (99.99, 10000)):
        if x.size >= need:
            out[f"p{q:g}"] = float(np.percentile(x, q))
    return out


def deadline_stats(lat_ms, deadline_ms):
    lat = np.asarray(lat_ms, dtype=np.float64)
    miss = lat > deadline_ms
    run = best = 0
    for m in miss:
        run = run + 1 if m else 0
        best = max(best, run)
    return {"deadline_ms": float(deadline_ms), "misses": int(miss.sum()),
            "miss_ratio": float(miss.mean()) if lat.size else 0.0,
            "max_lateness_ms": float(max(0.0, (lat - deadline_ms).max())) if lat.size else 0.0,
            "max_consecutive_misses": int(best),
            "margin_ms": float(deadline_ms - lat.max()) if lat.size else None}


def lag1_autocorr(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size < 3 or x.std() == 0:
        return 0.0
    x = x - x.mean()
    return float(np.dot(x[:-1], x[1:]) / np.dot(x, x))


def zero_miss_upper_bound(n, misses=0, confidence=0.95, rho=0.0):
    """One-sided upper confidence bound on the per-window miss probability.

    misses == 0: exact binomial (Clopper-Pearson) bound 1 - (1 - c)^(1/n).
    Dependence: consecutive windows are not independent. An AR(1)-style effective sample
    size n_eff = n (1 - rho) / (1 + rho) is used when rho > 0 (a heuristic correction,
    not a proof). The bound is a statement about the measured process under stationarity;
    it is NOT a worst-case (hard real-time) guarantee.
    """
    from scipy.stats import beta
    rho = max(0.0, min(rho, 0.999))
    n_eff = max(1.0, n * (1 - rho) / (1 + rho))
    out = {"n": int(n), "misses": int(misses), "confidence": confidence, "rho_lag1": rho,
           "n_effective": float(n_eff)}
    for tag, nn in (("iid", float(n)), ("ar1_adjusted", n_eff)):
        if misses == 0:
            out[f"upper_{tag}"] = 1 - (1 - confidence) ** (1 / nn)
        else:
            k = misses * nn / n
            out[f"upper_{tag}"] = float(beta.ppf(confidence, k + 1, nn - k))
    out["rule_of_three_iid"] = 3.0 / n if misses == 0 else None
    return out


def sequence_checks(expected_seq, received_seq):
    """Missing / duplicate / out-of-order accounting on sequence numbers."""
    exp = np.asarray(expected_seq, dtype=np.int64)
    rec = np.asarray(received_seq, dtype=np.int64)
    uniq, counts = np.unique(rec, return_counts=True)
    ooo = int(np.sum(np.diff(rec) < 0)) if rec.size > 1 else 0
    return {"expected": int(exp.size), "received": int(rec.size),
            "missing": int(np.setdiff1d(exp, uniq).size),
            "duplicates": int((counts - 1).sum()),
            "unexpected": int(np.setdiff1d(uniq, exp).size),
            "out_of_order": ooo}


def queue_occupancy(release_s, complete_s):
    """Number of windows released but not yet complete, sampled at every release.
    Both arrays on the same clock; complete may be NaN for never-completed windows."""
    rel = np.asarray(release_s, dtype=np.float64)
    com = np.asarray(complete_s, dtype=np.float64)
    com = np.where(np.isfinite(com), com, np.inf)
    done_sorted = np.sort(com)
    occ = np.arange(1, rel.size + 1) - np.searchsorted(done_sorted, rel, side="right")
    return occ


def throughput(complete_s):
    c = np.sort(np.asarray(complete_s, dtype=np.float64)[np.isfinite(complete_s)])
    if c.size < 2:
        return None
    return float((c.size - 1) / (c[-1] - c[0]))


def ccdf(x_ms):
    x = np.sort(np.asarray(x_ms, dtype=np.float64))
    p = 1.0 - np.arange(x.size) / x.size
    return x, p


def stage_table(stages):
    """{name: array_ms} -> {name: percentiles}."""
    return {k: percentiles(v) for k, v in stages.items()}


def verdict(lat_ms, deadline_ms, seq=None, dropped=0, aborted=None, outputs_ok=True):
    """Classify one run. A run with any drop/missing/duplicate/out-of-order, an abort, or a
    wrong output can never be 'zero-miss compliant'."""
    d = deadline_stats(lat_ms, deadline_ms)
    integrity = (dropped == 0 and aborted is None and outputs_ok
                 and (seq is None or (seq["missing"] == 0 and seq["duplicates"] == 0
                                      and seq["out_of_order"] == 0 and seq["unexpected"] == 0)))
    if not integrity:
        cls = "INVALID_FOR_ZERO_MISS_CLAIM"
    elif d["misses"] == 0:
        cls = "EMPIRICAL_DEADLINE_COMPLIANCE"
    else:
        cls = "DEMONSTRATED_DEADLINE_VIOLATIONS"
    return {"class": cls, "integrity_ok": bool(integrity), **d}


def summarize(lat_ms, deadline_ms, **kw):
    lat = np.asarray(lat_ms, dtype=np.float64)
    rho = lag1_autocorr(lat)
    v = verdict(lat, deadline_ms, **kw)
    return {"latency_ms": percentiles(lat), "deadline": v,
            "confidence": zero_miss_upper_bound(lat.size, v["misses"], rho=rho)}


def fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"
