"""SIMULATED board server for host-only tests (same wire protocol as board/e2e_rt_server.py).

Never presented as hardware evidence: every result it produces is labelled SIMULATED.
Service time per window = base_ms (busy wait) + an optional rare tail (prob tail_p,
extra tail_ms) + an optional one-off stall at stall_seq; outputs are taken from a
reference file (so the client's correctness checks exercise the real code path) and the
vote is the Python reference vote. A bounded queue of `slots` frames gives the same
backpressure semantics as the board ring.
"""
from __future__ import annotations

import argparse
import queue
import random
import socket
import struct
import sys
import threading
import time
from pathlib import Path

RES = struct.Struct("<IIbbb4h8dHB")
REC = 1024 * 8 * 4


def recv_exact(conn, n):
    b = bytearray()
    while len(b) < n:
        c = conn.recv(n - len(b))
        if not c:
            raise EOFError
        b += c
    return bytes(b)


def serve(port, ref=None, base_ms=16.0, tail_p=0.0, tail_ms=0.0, stall_seq=-1, stall_ms=0.0,
          slots=4, vote_k=5, seed=1, ready_evt=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from host.temporal_vote import TemporalVote
    rng = random.Random(seed)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    if ready_evt is not None:
        ready_evt.set()
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    q = queue.Queue(maxsize=slots)

    def rx():
        try:
            while True:
                tag = recv_exact(conn, 1)
                t_hdr = time.perf_counter()
                if tag == b"Q":
                    break
                seq, idx = struct.unpack("<II", recv_exact(conn, 8))
                recv_exact(conn, REC)
                q.put((seq, idx, t_hdr, time.perf_counter()))     # blocks when full
        except EOFError:
            pass
        q.put(None)
    threading.Thread(target=rx, daemon=True).start()
    conn.sendall(b"K" + b"0" * 64)
    vote = TemporalVote()
    n = 0
    while True:
        item = q.get()
        if item is None:
            break
        seq, idx, t_hdr, t_rx = item
        t_deq = time.perf_counter()
        svc = base_ms + (tail_ms if rng.random() < tail_p else 0.0)
        if seq == stall_seq:
            svc += stall_ms
        t_end = t_deq + svc / 1e3
        while time.perf_counter() < t_end:
            pass
        lg, c = ref[idx] if ref else ((0, 0, 0, 0), 0)
        vc, vn = vote.push(c, vote_k)
        t = time.perf_counter()
        conn.sendall(b"R" + RES.pack(seq, idx, c, vc, vn, *lg, t_hdr, t_rx, t_deq, t_deq,
                                     t_deq, t, t, t, 0, 0))
        n += 1
    conn.sendall(b"E" + struct.pack("<I", n))
    conn.close()
    srv.close()


def main():
    from tools.end_to_end_rt.pc_client import load_reference
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=50611)
    ap.add_argument("--reference")
    ap.add_argument("--base-ms", type=float, default=16.0)
    ap.add_argument("--tail-p", type=float, default=0.0)
    ap.add_argument("--tail-ms", type=float, default=0.0)
    ap.add_argument("--stall-seq", type=int, default=-1)
    ap.add_argument("--stall-ms", type=float, default=0.0)
    a = ap.parse_args()
    serve(a.port, load_reference(a.reference) if a.reference else None, a.base_ms, a.tail_p,
          a.tail_ms, a.stall_seq, a.stall_ms)


if __name__ == "__main__":
    main()
