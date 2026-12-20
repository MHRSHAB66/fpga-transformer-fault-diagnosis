"""HOST-ONLY probe of the PC timing primitives used by the PC client (not hardware evidence).

Measures (Windows, Python): cost of time.perf_counter, time.sleep granularity with and
without the 1 ms multimedia timer, and the release error of the absolute-time scheduler
(sleep to t-2 ms, then spin) over N releases at 20.48 ms.

    python -m tools.end_to_end_rt.pc_timer_probe --n 2000 --out artifacts/experiments/end_to_end_rt/host_only
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from tools.end_to_end_rt.analysis import PERIOD_MS, percentiles


def clock_overhead(n=200000):
    t0 = time.perf_counter()
    for _ in range(n):
        time.perf_counter()
    return (time.perf_counter() - t0) / n * 1e9


def sleep_error(req_ms, n=200):
    err = []
    for _ in range(n):
        a = time.perf_counter()
        time.sleep(req_ms / 1e3)
        err.append((time.perf_counter() - a) * 1e3 - req_ms)
    return percentiles(err)


def release_error(n, period_ms=PERIOD_MS, spin_ms=2.0):
    P = period_ms / 1e3
    T0 = time.perf_counter() + 0.2
    err = np.empty(n)
    for k in range(n):
        rel = T0 + k * P
        now = time.perf_counter()
        if rel - now > spin_ms / 1e3:
            time.sleep(rel - now - spin_ms / 1e3)
        while time.perf_counter() < rel:
            pass
        err[k] = (time.perf_counter() - rel) * 1e3
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"label": "HOST-ONLY (PC), not hardware evidence", "platform": platform.platform(),
           "python": platform.python_version(), "perf_counter_overhead_ns": clock_overhead(),
           "perf_counter_resolution_s": time.get_clock_info("perf_counter").resolution,
           "sleep_1ms_default_timer": sleep_error(1.0)}
    winmm = None
    if os.name == "nt":
        import ctypes
        winmm = ctypes.windll.winmm
        winmm.timeBeginPeriod(1)
    res["sleep_1ms_with_1ms_timer"] = sleep_error(1.0)
    err = release_error(a.n)
    if winmm is not None:
        winmm.timeEndPeriod(1)
    res["absolute_release_error_ms"] = percentiles(err)
    res["absolute_release_error_over_1ms"] = int((err > 1.0).sum())
    np.save(out / "pc_release_error_ms.npy", err)
    (out / "pc_timer_probe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
