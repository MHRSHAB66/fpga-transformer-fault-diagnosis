"""PC side of the PC -> board -> PC real-time experiment (research tool).

Releases raw windows at FIXED ABSOLUTE times t_rel(k) = T0 + k*P on the PC clock
(time.perf_counter = QueryPerformanceCounter on Windows), independent of the results
(no coordinated omission: a late send is charged to its window), receives one result per
window, optionally renders every result in a Tk window, and records everything on the PC
clock. Board timestamps travel in the result but are only ever differenced against other
board timestamps.

Modes
  periodic  one window per P (default 20.48 ms)
  maxrate   as fast as the board accepts, at most --max-inflight windows outstanding
            (release = send start); measures sustained throughput

Also: --gui (render each result, stamp after update_idletasks), --pc-load N (N busy
processes, normal priority), --pc-stall-at/--pc-stall-ms (one injected sender delay).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

from tools.end_to_end_rt import analysis as A

REC = 1024 * 8 * 4
RES = struct.Struct("<IIbbb4h8dHB")
P_S = 1024.0 / 50000.0


def load_windows(path, n_unique):
    buf = np.empty((n_unique, 8192), dtype=np.int32)
    with gzip.open(path, "rb") as f:
        for i in range(n_unique):
            b = f.read(REC)
            if len(b) != REC:
                raise ValueError("short input")
            buf[i] = np.frombuffer(b, dtype="<i4")
    return buf


def load_reference(path):
    ref = {}
    with open(path) as f:
        for line in f:
            v = line.split()
            ref[int(v[0])] = (tuple(int(x) for x in v[1:5]), int(v[5]))
    return ref


def _busy(stop_at):
    while time.time() < stop_at:
        pass


def recv_exact(sock, n):
    b = bytearray()
    while len(b) < n:
        c = sock.recv(n - len(b))
        if not c:
            raise EOFError
        b += c
    return bytes(b)


class Run:
    def __init__(self, cfg, windows, sock=None):
        self.cfg = cfg
        self.win = windows
        self.n = cfg.n_total
        self.P = cfg.period_ms / 1e3
        f = lambda: np.full(self.n, np.nan)     # noqa: E731
        self.t_rel, self.t_ss, self.t_se, self.t_rx, self.t_render = f(), f(), f(), f(), f()
        self.board = {}
        self.recv_order = []
        self.results = {}
        self.sem = threading.Semaphore(cfg.max_inflight)
        self.done = threading.Event()
        self.gui_q = queue.Queue(maxsize=1024)
        self.gui_overflow = 0
        self.end_count = None
        self.sock = sock
        self.error = None          # first communication error; the run is then ABORTED

    # ------------------------------------------------------------------ threads
    def sender(self):
        c, P = self.cfg, self.P
        T0 = time.perf_counter() + 1.0
        for k in range(self.n):
            idx = k % len(self.win)
            frame = b"W" + struct.pack("<II", k, idx) + self.win[idx].tobytes()
            if c.mode == "periodic":
                rel = T0 + k * P
                if k == c.pc_stall_at and c.pc_stall_ms > 0:
                    time.sleep(c.pc_stall_ms / 1e3)            # injected sender delay
                now = time.perf_counter()
                if rel - now > 0.002:
                    time.sleep(rel - now - 0.002)
                while time.perf_counter() < rel:
                    pass
            else:
                while not self.sem.acquire(timeout=0.5):
                    if self.done.is_set():
                        return
                rel = time.perf_counter()
            if self.done.is_set():
                return
            self.t_rel[k] = rel
            self.t_ss[k] = time.perf_counter()
            try:
                self.sock.sendall(frame)
            except OSError as e:
                self.error = self.error or "send: %r" % (e,)
                self.done.set()
                return
            self.t_se[k] = time.perf_counter()
        try:
            self.sock.sendall(b"Q")
        except OSError as e:
            self.error = self.error or "send Q: %r" % (e,)

    def receiver(self):
        try:
            while True:
                tag = recv_exact(self.sock, 1)
                if tag == b"R":
                    body = recv_exact(self.sock, RES.size)
                    t = time.perf_counter()
                    v = RES.unpack(body)
                    seq = v[0]
                    self.t_rx[seq] = t
                    self.results[seq] = v
                    self.recv_order.append(seq)
                    if self.cfg.mode == "maxrate":
                        self.sem.release()
                    if self.cfg.gui:
                        try:
                            self.gui_q.put_nowait((seq, v[2], v[3], v[4]))
                        except queue.Full:
                            self.gui_overflow += 1
                elif tag == b"E":
                    self.end_count = struct.unpack("<I", recv_exact(self.sock, 4))[0]
                    break
                else:
                    raise ValueError("unexpected tag %r" % tag)
        except EOFError:
            if self.end_count is None:
                self.error = self.error or "connection closed before end of stream"
        except (OSError, ValueError) as e:      # reset/abort/timeout: record, never hang
            self.error = self.error or "receive: %r" % (e,)
        self.done.set()

    # ------------------------------------------------------------------ gui
    def gui_loop(self):
        import tkinter as tk
        root = tk.Tk()
        root.title("SP-E2E-RT: result display (research)")
        lab = tk.Label(root, text="waiting", font=("Consolas", 28), width=34)
        lab.pack(padx=20, pady=20)
        names = ["normal", "imbalance", "misalignment", "bearing"]

        def tick():
            while True:
                try:
                    seq, cls, vc, vn = self.gui_q.get_nowait()
                except queue.Empty:
                    break
                lab.config(text="#%d %s | vote %s (%d)" % (seq, names[cls], names[vc] if vc >= 0
                                                          else "-", vn))
                root.update_idletasks()
                self.t_render[seq] = time.perf_counter()
            if self.done.is_set() and self.gui_q.empty():
                root.after(200, root.destroy)
                return
            root.after(1, tick)
        root.after(1, tick)
        root.mainloop()


def run(cfg):
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    print("loading %d windows ..." % cfg.n_unique, flush=True)
    win = load_windows(cfg.raw, cfg.n_unique)
    sock = socket.create_connection((cfg.host, cfg.port), timeout=120)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    tag = recv_exact(sock, 1)
    if tag != b"K":
        raise RuntimeError("server not ready: %r" % tag)
    bit_sha = recv_exact(sock, 64).decode()
    sock.settimeout(None)
    print("server ready, bit_sha256=%s" % bit_sha, flush=True)
    winmm = None
    if os.name == "nt":
        import ctypes
        winmm = ctypes.windll.winmm
        winmm.timeBeginPeriod(1)
    loads = []
    if cfg.pc_load:
        import multiprocessing as mp
        stop_at = time.time() + cfg.n_total * P_S * 2 + 30
        loads = [mp.Process(target=_busy, args=(stop_at,), daemon=True) for _ in range(cfg.pc_load)]
        for p in loads:
            p.start()
    r = Run(cfg, win, sock)
    t_start = time.perf_counter()
    rx = threading.Thread(target=r.receiver, daemon=True)
    rx.start()
    if cfg.receive_timeout_s:
        sock.settimeout(cfg.receive_timeout_s)   # a silent peer ends the run as ABORTED
    tx = threading.Thread(target=r.sender, daemon=True)
    tx.start()
    if cfg.gui:
        r.gui_loop()
    r.done.wait()
    tx.join(timeout=10)
    wall = time.perf_counter() - t_start
    for p in loads:
        p.terminate()
    if winmm is not None:
        winmm.timeEndPeriod(1)
    sock.close()
    return finalize(cfg, r, bit_sha, wall, out)


def finalize(cfg, r, bit_sha, wall, out):
    n = r.n
    keys = ["seq", "idx", "cls", "vote_class", "vote_count", "l0", "l1", "l2", "l3", "b_hdr", "b_rx",
            "b_deq", "b_start", "b_send_done", "b_done", "b_vote", "b_tx", "res", "flags"]
    B = {k: np.full(n, np.nan) for k in keys}
    for seq, v in r.results.items():
        for k, x in zip(keys, v):
            B[k][seq] = x
    np.savez(out / "pc_raw.npz", t_rel=r.t_rel, t_send_start=r.t_ss, t_send_end=r.t_se,
             t_rx=r.t_rx, t_render=r.t_render, recv_order=np.array(r.recv_order),
             **{"b_" + k if not k.startswith("b_") else k: v for k, v in B.items()})
    got = np.isfinite(r.t_rx)
    lat = (r.t_rx - r.t_rel) * 1e3                       # window ready -> result at PC
    seqchk = A.sequence_checks(np.arange(n), np.array(r.recv_order))
    # correctness against the C-model reference and the Python vote reference
    outputs = {"checked": 0}
    if cfg.reference:
        ref = load_reference(cfg.reference)
        ok_cls = ok_lg = 0
        for seq in range(n):
            if not got[seq]:
                continue
            idx = int(B["idx"][seq])
            lg_ref, c_ref = ref[idx]
            ok_cls += int(B["cls"][seq]) == c_ref
            ok_lg += tuple(int(B[k][seq]) for k in ("l0", "l1", "l2", "l3")) == lg_ref
        outputs = {"checked": int(got.sum()), "class_equal_ref": ok_cls, "logits_equal_ref": ok_lg}
        if np.nanmax(B["vote_count"]) >= 0:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from host.temporal_vote import vote_sequence
            order = [s for s in r.recv_order]
            vs = vote_sequence([int(B["cls"][s]) for s in order], cfg.vote_k)
            outputs["vote_equal_ref"] = int(sum(int(B["vote_class"][s]) == v[0] and
                                                int(B["vote_count"][s]) == v[1]
                                                for s, v in zip(order, vs)))
    outputs_ok = (outputs.get("checked", 0) == 0 or
                  (outputs["class_equal_ref"] == outputs["checked"] == outputs["logits_equal_ref"]
                   and outputs.get("vote_equal_ref", outputs["checked"]) == outputs["checked"]))
    w = cfg.warmup
    acc = slice(w, n)
    board_service = (B["b_tx"] - B["b_rx"]) * 1e3          # board clock only
    stages = {
        "release_lateness_pc": (r.t_ss - r.t_rel) * 1e3,
        "pc_send_call": (r.t_se - r.t_ss) * 1e3,
        "board_frame_receive": (B["b_rx"] - B["b_hdr"]) * 1e3,
        "board_queue_wait": (B["b_deq"] - B["b_rx"]) * 1e3,
        "board_copy_mm2s": (B["b_send_done"] - B["b_start"]) * 1e3,
        "board_fpga_s2mm": (B["b_done"] - B["b_send_done"]) * 1e3,
        "board_class_vote_read": (B["b_vote"] - B["b_done"]) * 1e3,
        "board_rx_to_tx": board_service,
        # same-clock intervals on each side; their difference = wire + both TCP stacks
        "network_and_stacks": ((r.t_rx - r.t_ss) - (B["b_tx"] - B["b_hdr"])) * 1e3,
    }
    summary = {
        "tool": "pc_client", "mode": cfg.mode, "n_total": n, "warmup": w, "period_ms": cfg.period_ms,
        "gui": bool(cfg.gui), "pc_load": cfg.pc_load, "pc_stall": [cfg.pc_stall_at, cfg.pc_stall_ms],
        "board_bit_sha256": bit_sha, "wall_s": wall, "received": int(got.sum()),
        "board_end_count": r.end_count, "gui_queue_overflow": r.gui_overflow,
        "sequence": seqchk, "outputs": outputs, "outputs_ok": bool(outputs_ok),
        "throughput_results_per_s": A.throughput(r.t_rx[acc]),
        "required_windows_per_s": 1000.0 / A.PERIOD_MS,
        "aborted": r.error,
        "D_ready_to_result": A.summarize(lat[acc], A.PERIOD_MS, seq=seqchk,
                                         dropped=int((~got).sum()), outputs_ok=outputs_ok,
                                         aborted=r.error),
        "D_warmup_max_ms": float(np.nanmax(lat[:w])) if w else None,
        "stages_ms": {k: A.percentiles(v[acc]) for k, v in stages.items()},
        "release_jitter_ms": A.percentiles(stages["release_lateness_pc"][acc]),
        "queue_occupancy_pc_max": int(A.queue_occupancy(r.t_rel, r.t_rx).max()),
        "board_ring_occupancy_max": int(A.queue_occupancy(B["b_rx"][got], B["b_deq"][got]).max())
        if got.any() else None,
        "stale_over_2P": int(np.sum(lat[acc] > 2 * A.PERIOD_MS)),
    }
    if cfg.gui:
        rend = (r.t_render - r.t_rel) * 1e3
        summary["E_ready_to_gui_update"] = A.summarize(rend[acc], A.PERIOD_MS)
        summary["gui_rendered"] = int(np.isfinite(r.t_render).sum())
        summary["stages_ms"]["pc_result_to_gui_update"] = A.percentiles(
            ((r.t_render - r.t_rx) * 1e3)[acc])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    d = summary["D_ready_to_result"]
    print(json.dumps({"received": summary["received"], "seq": seqchk, "outputs_ok": outputs_ok,
                      "latency_ms": d["latency_ms"], "misses": d["deadline"]["misses"],
                      "throughput": summary["throughput_results_per_s"]}, indent=1), flush=True)
    return summary


def parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="192.168.2.99")
    ap.add_argument("--port", type=int, default=50601)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--n-unique", type=int, default=4096)
    ap.add_argument("--n-total", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--mode", choices=["periodic", "maxrate"], default="periodic")
    ap.add_argument("--period-ms", type=float, default=A.PERIOD_MS)
    ap.add_argument("--max-inflight", type=int, default=2)
    ap.add_argument("--vote-k", type=int, default=5)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--pc-load", type=int, default=0)
    ap.add_argument("--pc-stall-at", type=int, default=-1)
    ap.add_argument("--pc-stall-ms", type=float, default=0.0)
    ap.add_argument("--receive-timeout-s", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
