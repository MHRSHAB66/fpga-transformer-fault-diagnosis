#!/usr/bin/env python3
"""PC -> board -> PC real-time server (Python 3.6 on the Z-Turn; research tool).

The PC sends each raw window (1024 x 8 signed 24-bit ADC codes in int32 = 32,768 bytes)
over TCP at its own fixed release times; the board runs the deployed raw-input core
(on-FPGA z-score + INT10 + Transformer + class [+ temporal vote]) and returns one fixed
result record per window. No window is skipped and nothing is dropped: when all ring
slots are full the receiver stops reading, TCP applies backpressure, and the PC records
the late send (release lateness).

Processes (forked before the overlay is loaded):
  RECEIVER  (CPU rx_cpu, SCHED_FIFO rx_prio): reads frames straight into a shared-memory
            ring of N_SLOTS x 32 KiB, timestamps first byte and frame completion, posts
            (slot, seq, idx, t_hdr, t_rx) on a pipe; waits on a free-slot pipe.
  INFERENCE (this process, CPU inf_cpu, SCHED_FIFO inf_prio): dequeue -> copy into the DMA
            buffer -> MM2S -> FPGA -> S2MM -> pred_class (checked vs logits) -> vote read
            -> send result record.

Wire (little endian). PC->board: b'W' + <II seq, idx> + 32,768-byte payload | b'Q'.
Board->PC: b'K' + 64-byte bit sha256 hex (ready) | b'R' + RES | b'E' + <I processed>.
RES = <IIbbb4h8dHB: seq, idx, cls, vote_class, vote_count, logits[4], t_hdr, t_rx, t_deq,
      t_start, t_send_done, t_done, t_vote, t_tx, reserved, flags   (board clock; ring
      occupancy is derived afterwards from t_rx / t_deq)

Usage (inside <DEP>/driver, PYTHONPATH there, under temp_guard.sh):
  python3.6 -u e2e_rt_server.py <bit> <port> <inf_cpu> <inf_prio> <rx_cpu> <rx_prio>
      <out_dir> <vote_k> <stall_seq> <stall_ms>
Exit: 0 ok, 5 temperature, 6 no client, 7 aborted.
"""
import hashlib
import json
import mmap
import os
import resource
import signal
import socket
import struct
import sys
import time

import numpy as np

XADC = "/sys/bus/iio/devices/iio:device0"
STOP_C = 75.0
REC = 1024 * 8 * 4
N_SLOTS = 4
HDR = struct.Struct("<II")
MSG = struct.Struct("<IIIdd")                   # slot, seq, idx, t_hdr, t_rx
RES = struct.Struct("<IIbbb4h8dHB")
QUIT_SLOT = 0xFFFFFFFF


def temp_c():
    try:
        off = float(open(XADC + "/in_temp0_offset").read())
        scl = float(open(XADC + "/in_temp0_scale").read())
        return (float(open(XADC + "/in_temp0_raw").read()) + off) * scl / 1000.0
    except Exception:
        return None


QUICKACK = os.environ.get("E2E_QUICKACK") == "1"     # optional improvement experiment
TCP_QUICKACK = 12                                       # Linux; not sticky, re-armed per recv


def recv_exact(conn, view):
    got = 0
    while got < len(view):
        n = conn.recv_into(view[got:], len(view) - got)
        if n == 0:
            raise EOFError
        if QUICKACK:
            conn.setsockopt(socket.IPPROTO_TCP, TCP_QUICKACK, 1)
        got += n


def receiver(conn, ring, ready_w, free_r, rx_cpu, rx_prio):
    os.sched_setaffinity(0, {rx_cpu})
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(rx_prio))
    free = list(range(N_SLOTS))
    hdr = bytearray(HDR.size)
    tag = bytearray(1)
    try:
        while True:
            recv_exact(conn, memoryview(tag))
            t_hdr = time.perf_counter()
            if tag[0] == ord("Q"):
                break
            recv_exact(conn, memoryview(hdr))
            seq, idx = HDR.unpack(hdr)
            if not free:                       # ring full: block here -> TCP backpressure
                free.append(struct.unpack("<I", os.read(free_r, 4))[0])
            slot = free.pop(0)
            recv_exact(conn, memoryview(ring)[slot * REC:(slot + 1) * REC])
            t_rx = time.perf_counter()
            os.write(ready_w, MSG.pack(slot, seq, idx, t_hdr, t_rx))
            while True:                        # collect any freed slots without blocking
                try:
                    free.append(struct.unpack("<I", os.read(free_r, 4))[0])
                except BlockingIOError:
                    break
    except EOFError:
        pass
    os.write(ready_w, MSG.pack(QUIT_SLOT, 0, 0, 0.0, 0.0))
    os._exit(0)


class Abort(Exception):
    pass


def _raise(msg):
    def h(*_):
        raise Abort(msg)
    return h


def main():
    bit, port = sys.argv[1], int(sys.argv[2])
    inf_cpu, inf_prio, rx_cpu, rx_prio = (int(v) for v in sys.argv[3:7])
    out, vote_k = sys.argv[7], int(sys.argv[8])
    stall_seq, stall_ms = int(sys.argv[9]), float(sys.argv[10])
    os.makedirs(out)
    bit_sha = hashlib.sha256(open(bit, "rb").read()).hexdigest()
    t0c = temp_c()
    if t0c is None or t0c >= STOP_C:
        print("ABORT temperature gate %s" % t0c, flush=True)
        sys.exit(5)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    srv.settimeout(300)
    print("LISTEN port=%d bit_sha256=%s temp=%.1f" % (port, bit_sha, t0c), flush=True)
    try:
        conn, peer = srv.accept()
    except socket.timeout:
        print("ABORT no client", flush=True)
        sys.exit(6)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    ring = mmap.mmap(-1, N_SLOTS * REC)
    ready_r, ready_w = os.pipe()
    free_r, free_w = os.pipe()
    os.set_blocking(free_r, False)
    pid = os.fork()
    if pid == 0:
        os.close(ready_r)
        os.close(free_w)
        receiver(conn, ring, ready_w, free_r, rx_cpu, rx_prio)
    os.close(ready_w)
    os.close(free_r)

    from fault_classifier import FaultClassifier, HardwareBackend
    signal.signal(signal.SIGTERM, _raise("SIGTERM (guard or operator)"))
    signal.signal(signal.SIGALRM, _raise("DMA timeout"))
    clf = FaultClassifier(backend=HardwareBackend(bit, wait_timeout=10.0))
    be = clf.backend
    has_vote = bool(getattr(be, "has_vote", False))
    if has_vote:
        be.set_vote_k(vote_k)
    os.sched_setaffinity(0, {inf_cpu})
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(inf_prio))
    print("META peer=%s class_source=%s vote=%s vote_k=%d sched=FIFO%d/cpu%d rx=FIFO%d/cpu%d "
          "slots=%d" % (peer[0], clf.class_source, has_vote, vote_k, inf_prio, inf_cpu, rx_prio,
                        rx_cpu, N_SLOTS), flush=True)
    conn.sendall(b"K" + bit_sha.encode())
    rows, aborted, maxt = [], None, t0c
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    view = memoryview(ring)
    try:
        while True:
            msg = os.read(ready_r, MSG.size)
            slot, seq, idx, t_hdr, t_rx = MSG.unpack(msg)
            if slot == QUIT_SLOT:
                break
            t_deq = time.perf_counter()
            t_start = time.perf_counter()
            be._in[:] = np.frombuffer(view[slot * REC:(slot + 1) * REC], dtype="<i4")
            os.write(free_w, struct.pack("<I", slot))
            signal.alarm(5)
            be.dma.recvchannel.transfer(be._out)
            be.dma.sendchannel.transfer(be._in)
            be._wait(be.dma.sendchannel)
            t_sd = time.perf_counter()
            be._wait(be.dma.recvchannel)
            t_done = time.perf_counter()
            logits = np.array(be._out, dtype=np.int64)
            c = clf._decide(logits)
            vc, vn = be.read_vote() if has_vote else (-1, -1)
            t_vote = time.perf_counter()
            signal.alarm(0)
            t_tx = time.perf_counter()
            rec = RES.pack(seq, idx, c, vc, vn, *[int(v) for v in logits], t_hdr, t_rx, t_deq,
                           t_start, t_sd, t_done, t_vote, t_tx, 0, 0)
            conn.sendall(b"R" + rec)
            rows.append((seq, idx, c, vc, vn, t_hdr, t_rx, t_deq, t_start, t_sd, t_done, t_vote,
                         t_tx))
            if seq == stall_seq and stall_ms > 0:
                t_s = time.perf_counter()
                while time.perf_counter() - t_s < stall_ms / 1e3:   # injected processing delay
                    pass
            if len(rows) % 250 == 0:
                tc = temp_c()
                if tc is not None:
                    maxt = max(maxt, tc)
                    if tc >= STOP_C:
                        aborted = "temperature %.2f" % tc
                        break
    except Abort as e:
        aborted = str(e)
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    try:
        conn.sendall(b"E" + struct.pack("<I", len(rows)))
    except OSError:
        pass
    a = np.array(rows, dtype=np.float64) if rows else np.zeros((0, 13))
    names = ["seq", "idx", "cls", "vote_class", "vote_count", "t_hdr", "t_rx", "t_deq", "t_start",
             "t_send_done", "t_done", "t_vote", "t_tx"]
    np.savez(os.path.join(out, "server_raw.npz"), **{n: a[:, i] for i, n in enumerate(names)})
    summ = {"tool": "e2e_rt_server", "quickack": QUICKACK, "bit": bit, "bit_sha256": bit_sha, "processed": len(rows),
            "aborted": aborted, "has_vote": has_vote, "vote_k": vote_k, "slots": N_SLOTS,
            "stall_seq": stall_seq, "stall_ms": stall_ms,
            "involuntary_ctx_switches": ru1.ru_nivcsw - ru0.ru_nivcsw,
            "major_faults": ru1.ru_majflt - ru0.ru_majflt,
            "temp_c": {"start": t0c, "max": maxt, "end": temp_c()}}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("SUMMARY " + json.dumps(summ), flush=True)
    try:
        os.waitpid(pid, 0)
    except OSError:
        pass
    sys.exit(7 if aborted else 0)


if __name__ == "__main__":
    main()
