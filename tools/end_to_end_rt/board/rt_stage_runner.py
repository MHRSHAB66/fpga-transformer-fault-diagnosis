#!/usr/bin/env python3
"""Instrumented board-boundary real-time runner (Python 3.6 on the Z-Turn; research tool).

Same timed loop as tools/board/fpga_rt_acceptance.py (validated 2026-10-24): windows
PRELOADED into RAM, released on a fixed absolute clock every P = 20.48 ms, each processed
once (late windows are processed late and counted, never skipped). Additions:

  * bitstream SHA-256 computed on the board and written to the summary (identity evidence)
  * per-window stage timestamps on time.perf_counter (CLOCK_MONOTONIC):
      release    t0 + k*P (intended)            start      copy into DMA buffer begins
      copy_done  copy finished                  send_done  MM2S complete
      done       S2MM complete                  class_done pred_class read + checked
      vote_done  vote_class / vote_count read (vote overlays only; else = class_done)
  * vote_k set before the run; vote class/count recorded every window
  * optional: mlockall (memory locked, no paging) and gc.disable during the timed loop
    (both OFF by default = identical behaviour to the validated runner)

Usage (inside <DEP>/driver with PYTHONPATH there, under temp_guard.sh):
  python3.6 -u rt_stage_runner.py <bit> <in.i32.gz> <n_unique> <n_total> <warmup> <cpu> <prio>
      <out_dir> <vote_k> <mlock:0|1> <gcoff:0|1>
Exit: 0 ok, 5 temperature gate, 7 aborted.
"""
import ctypes
import gc
import gzip
import hashlib
import json
import os
import resource
import signal
import sys
import threading
import time

import numpy as np
from fault_classifier import FaultClassifier, HardwareBackend

XADC = "/sys/bus/iio/devices/iio:device0"
STOP_C = 75.0
TEMP_STALE_S = 30.0
DMA_WATCHDOG_S = 5
P = 1024.0 / 50000.0
REC = 1024 * 8 * 4
MCL_CURRENT, MCL_FUTURE = 1, 2


class TempMonitor(threading.Thread):
    def __init__(self, interval=1.0):
        threading.Thread.__init__(self)
        self.daemon = True
        self.interval = interval
        self.lock = threading.Lock()
        self.temp, self.last, self.stop_flag = None, None, False
        self.off = float(open(XADC + "/in_temp0_offset").read())
        self.scl = float(open(XADC + "/in_temp0_scale").read())

    def run(self):
        while not self.stop_flag:
            try:
                with open(XADC + "/in_temp0_raw") as f:
                    t = (float(f.read()) + self.off) * self.scl / 1000.0
                with self.lock:
                    self.temp, self.last = t, time.monotonic()
            except Exception:
                pass
            time.sleep(self.interval)

    def snapshot(self):
        with self.lock:
            return self.temp, (None if self.last is None else time.monotonic() - self.last)


class Abort(Exception):
    pass


def _raise(msg):
    def h(*_):
        raise Abort(msg)
    return h


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    bit, in_path = sys.argv[1], sys.argv[2]
    n_unique, n_total, warmup = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    cpu, prio, out = int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
    vote_k, mlock, gcoff = int(sys.argv[9]), sys.argv[10] == "1", sys.argv[11] == "1"
    os.makedirs(out)
    signal.signal(signal.SIGTERM, _raise("SIGTERM (guard or operator)"))
    signal.signal(signal.SIGALRM, _raise("DMA timeout"))
    bit_sha = sha256(bit)
    hwh = bit[:-4] + ".hwh"
    hwh_sha = sha256(hwh) if os.path.exists(hwh) else None
    mon = TempMonitor()
    mon.start()
    w0 = time.monotonic()
    t0c, _ = mon.snapshot()
    while t0c is None and time.monotonic() - w0 < TEMP_STALE_S:
        time.sleep(0.2)
        t0c, _ = mon.snapshot()
    print("TEMP_START=%s BIT_SHA256=%s" % (t0c, bit_sha), flush=True)
    if t0c is None or t0c >= STOP_C:
        print("ABORT temperature gate", flush=True)
        sys.exit(5)

    a = time.perf_counter()
    buf = np.empty((n_unique, 8192), dtype=np.int32)
    with gzip.open(in_path, "rb") as f:
        for i in range(n_unique):
            b = f.read(REC)
            if len(b) != REC:
                print("ABORT short input at %d" % i, flush=True)
                sys.exit(7)
            buf[i] = np.frombuffer(b, dtype="<i4")
    load_s = time.perf_counter() - a

    clf = FaultClassifier(backend=HardwareBackend(bit, wait_timeout=10.0))
    be = clf.backend
    decide = clf._decide
    has_vote = bool(getattr(be, "has_vote", False))
    if has_vote:
        be.set_vote_k(vote_k)
    os.sched_setaffinity(0, {cpu})
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(prio))
    sched = "SCHED_FIFO prio %d, cpu %s" % (prio, sorted(os.sched_getaffinity(0)))
    mlock_rc = None
    if mlock:
        mlock_rc = ctypes.CDLL("libc.so.6", use_errno=True).mlockall(MCL_CURRENT | MCL_FUTURE)
    print("META n_unique=%d n_total=%d warmup=%d sched=%s class_source=%s vote=%s vote_k=%d "
          "mlock=%s gcoff=%s" % (n_unique, n_total, warmup, sched.replace(" ", "_"),
                                 clf.class_source, has_vote, vote_k, mlock_rc, gcoff), flush=True)

    T = {k: np.zeros(n_total) for k in ("release", "start", "copy_done", "send_done", "done",
                                         "class_done", "vote_done")}
    cls = np.full(n_total, -1, dtype=np.int8)
    vcls = np.full(n_total, -1, dtype=np.int8)
    vcnt = np.full(n_total, -1, dtype=np.int8)
    lg = np.zeros((n_total, 4), dtype=np.int16)
    aborted, done, maxt = None, 0, t0c
    if gcoff:
        gc.collect()
        gc.disable()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    T0 = time.perf_counter() + 0.5
    try:
        for k in range(n_total):
            release = T0 + k * P
            now = time.perf_counter()
            if release - now > 0.0005:
                time.sleep(release - now - 0.0005)
            while time.perf_counter() < release:
                pass
            s0 = time.perf_counter()
            be._in[:] = buf[k % n_unique]
            s0b = time.perf_counter()
            signal.alarm(DMA_WATCHDOG_S)
            be.dma.recvchannel.transfer(be._out)
            be.dma.sendchannel.transfer(be._in)
            be._wait(be.dma.sendchannel)
            s1 = time.perf_counter()
            be._wait(be.dma.recvchannel)
            s2 = time.perf_counter()
            logits = np.array(be._out, dtype=np.int64)
            c = decide(logits)
            s3 = time.perf_counter()
            if has_vote:
                vc, vn = be.read_vote()
            else:
                vc, vn = -1, -1
            s4 = time.perf_counter()
            signal.alarm(0)
            for key, v in (("release", release), ("start", s0), ("copy_done", s0b),
                           ("send_done", s1), ("done", s2), ("class_done", s3), ("vote_done", s4)):
                T[key][k] = v
            cls[k], vcls[k], vcnt[k], lg[k] = c, vc, vn, logits
            done = k + 1
            if k % 250 == 0:
                tc, stale = mon.snapshot()
                if tc is not None:
                    maxt = max(maxt, tc)
                if tc is not None and tc >= STOP_C:
                    aborted = "temperature %.3f C at window %d" % (tc, k)
                    break
                if stale is not None and stale >= TEMP_STALE_S:
                    aborted = "no valid temperature for %.0f s at window %d" % (stale, k)
                    break
    except Abort as e:
        signal.alarm(0)
        aborted = "%s at window %d" % (e, done)
    if gcoff:
        gc.enable()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    mon.stop_flag = True
    n = done
    np.savez(os.path.join(out, "rt_stage_raw.npz"), cls=cls[:n], vote_class=vcls[:n],
             vote_count=vcnt[:n], logits=lg[:n], window_index=np.arange(n) % n_unique,
             **{k: v[:n] - T0 for k, v in T.items()})
    resp = (T["vote_done"][:n] - T["release"][:n]) * 1e3
    acc = resp[warmup:]
    summ = {"tool": "rt_stage_runner", "bit": bit, "bit_sha256": bit_sha, "hwh_sha256": hwh_sha,
            "n_unique": n_unique, "n_total": n_total, "executed": n, "warmup": warmup,
            "aborted": aborted, "sched": sched, "class_source": clf.class_source,
            "has_vote": has_vote, "vote_k": vote_k, "mlock": mlock, "mlock_rc": mlock_rc,
            "gc_disabled": gcoff, "preload_s": round(load_s, 3), "period_ms": P * 1e3,
            "boundary": "release -> vote register read (vote overlays) or class read",
            "acceptance_windows": int(len(acc)),
            "deadline_misses": int((acc > P * 1e3).sum()),
            "response_ms_max": round(float(acc.max()), 3) if len(acc) else None,
            "involuntary_ctx_switches": ru1.ru_nivcsw - ru0.ru_nivcsw,
            "voluntary_ctx_switches": ru1.ru_nvcsw - ru0.ru_nvcsw,
            "minor_faults": ru1.ru_minflt - ru0.ru_minflt,
            "major_faults": ru1.ru_majflt - ru0.ru_majflt,
            "temp_c": {"start": t0c, "max": maxt, "end": mon.snapshot()[0]}}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("SUMMARY " + json.dumps(summ), flush=True)
    sys.exit(7 if aborted else 0)


if __name__ == "__main__":
    main()
