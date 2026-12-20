"""Host-only models of the periodic pipeline (SIMULATED; never hardware evidence).

* `fifo_response`: single FIFO server, releases at k*T, service times c_k (Lindley):
    start_k = max(release_k, finish_{k-1}),  finish_k = start_k + c_k,
    response_k = finish_k - release_k.
* `closed_loop_measurement`: the naive measurement "release the next window T after the
  previous one finished" (or right away if late) -- the coordinated-omission pattern: a
  stall delays all later releases, so their own latency looks normal and the backlog is
  never observed.
* `recovery_windows`: windows needed to drain a backlog B when every window has slack
  T - C (bounded service C < T).
* `pipeline_bound`: worst-case response of a chain of stages each with a bounded service
  time and a FIFO buffer, releases every T, when every stage's bound is < T (each stage
  is then never backlogged: response = sum of stage bounds).
"""
from __future__ import annotations

import math

import numpy as np


def fifo_response(service_ms, period_ms):
    c = np.asarray(service_ms, dtype=np.float64)
    rel = np.arange(c.size) * period_ms
    fin = np.empty_like(c)
    prev = -np.inf
    for k in range(c.size):
        start = max(rel[k], prev)
        prev = fin[k] = start + c[k]
    return fin - rel, rel, fin


def closed_loop_measurement(service_ms, period_ms):
    """Latency as a naive 'sleep after completion' loop would report it."""
    c = np.asarray(service_ms, dtype=np.float64)
    t = 0.0
    lat = np.empty_like(c)
    for k in range(c.size):
        lat[k] = c[k]                      # measured from its own (delayed) release
        t += max(period_ms, c[k])
    return lat


def recovery_windows(backlog_ms, service_ms, period_ms):
    slack = period_ms - service_ms
    if slack <= 0:
        return math.inf
    return int(math.ceil(backlog_ms / slack))


def pipeline_bound(stage_bounds_ms, period_ms):
    """Sum of per-stage worst cases if each is < period (no stage backlog), else None."""
    b = list(stage_bounds_ms)
    if any(x >= period_ms for x in b):
        return None
    return float(sum(b))


def coordinated_omission_demo(n=3000, period_ms=20.48, base_ms=16.0, stall_at=1000,
                              stall_ms=200.0):
    c = np.full(n, base_ms)
    c[stall_at] += stall_ms
    true, _, _ = fifo_response(c, period_ms)
    naive = closed_loop_measurement(c, period_ms)
    return {"stall_ms": stall_ms, "true_misses": int((true > period_ms).sum()),
            "true_max_ms": float(true.max()),
            "naive_misses": int((naive > period_ms).sum()), "naive_max_ms": float(naive.max()),
            "recovery_windows_predicted": recovery_windows(stall_ms + base_ms - period_ms,
                                                           base_ms, period_ms)}
