#!/usr/bin/env python3
"""Optimized PC -> board -> PC real-time server (Python 3.6 on the Z-Turn; research tool).

Single process, one event loop on one CPU (SCHED_FIFO), no fork, no IPC:

  * the socket is non-blocking; chunks of window k+1 are written straight into the DMA input
    buffer while the FPGA is still computing window k (the input buffer is free as soon as
    MM2S of window k is idle -- the core has then consumed the whole window);
  * a window is started on the DMA as soon as its last chunk is in the buffer and the
    previous window's S2MM is complete;
  * the loop only spins while a DMA is in flight (as the deployed driver already does in
    channel.wait()); otherwise it sleeps in select(), so it never trips the RT throttle.

The validated hardware path is unchanged: the same overlay, the same PYNQ DMA channel
transfer()/wait() calls (wait() is still called after the idle bit is seen, so PYNQ's cache
maintenance is untouched), the same register semantics (ap_vld checked, FPGA class checked
against the argmax of the FPGA logits). Only the scheduling of host work around it changes.

Options (argv after the fixed ones are key=value):
  (payload format i32|p24 and chunk size come from the client hello)
  unpack=numpy|c     p24 unpacking implementation (c = ctypes, libunpack24.so next to this file)
  busy_poll=<us>     SO_BUSY_POLL on the connection (0 = off)
  idle_poll_ms=<ms>  when idle, wake from select() at least every <ms> and call recv(); with
                     busy_poll set each such recv() polls the NIC queue once (works around RX
                     packets left in the ring until the next packet arrives; 0 = plain select)
  quickack=0|1       re-arm TCP_QUICKACK after every recv
  tx_nudge_us=<us>   send a 1-byte no-op (b"N") this long after every result record: a small
                     result occasionally left unsent/undelivered until the next packet follows
                     (measured: board->PC spikes up to 12.6 ms); the PC ignores b"N" (0 = off)
  rcvbuf=<bytes>     SO_RCVBUF (0 = kernel default)
  fastreg=0|1        read result registers through PYNQ's own MMIO numpy view (same mapping,
                     same order of reads as the driver) instead of MMIO.read()
  ack_probe=0|1      record when the PC's TCP ACK of each result arrives (unsent+unacked bytes
                     of the socket reach 0, ioctl SIOCOUTQ), board clock; diagnostic only
  mlock=0|1, gcoff=0|1
  backend=hw|sim     sim: no FPGA; reference logits after sim_ms (PC tests only)

Wire (little endian).
  PC->board: b'H' + HELLO | b'C' + CHDR + payload | b'N' (no-op nudge) | b'Q'
  board->PC: b'K' + 64-byte bit sha256 hex | b'R' + RES | b'N' (no-op) | b'E' + END
Exit: 0 ok, 5 temperature, 6 no client, 7 aborted.
"""
try:
    import fcntl
except ImportError:                              # PC-side simulated tests
    fcntl = None
import gc
import hashlib
import json
import os
try:
    import resource
except ImportError:                              # PC-side simulated tests (Windows)
    resource = None
import select
import signal
import socket
import struct
import sys
import time

import numpy as np

XADC = "/sys/bus/iio/devices/iio:device0"
STOP_C = 75.0
SAMPLES, CH = 1024, 8
WORDS = SAMPLES * CH
HELLO = struct.Struct("<III")                  # fmt (0 i32, 1 p24), chunk_samples, n_total
CHDR = struct.Struct("<IIHH")                  # seq, idx, chunk, n_chunks
RES = struct.Struct("<IIbbb4h8dIH")
# RES: seq, idx, cls, vote_class, vote_count, logits[4],
#      t_first_rx, t_last_hdr, t_last_rx, t_start, t_send_done, t_done, t_vote, t_tx,
#      chunks, flags            (board clock)
END = struct.Struct("<II")                     # processed, errors
FLAG_SEQ_GAP, FLAG_CHUNK_ORDER = 1, 2
SO_BUSY_POLL, TCP_QUICKACK = 46, 12


def temp_c():
    try:
        off = float(open(XADC + "/in_temp0_offset").read())
        scl = float(open(XADC + "/in_temp0_scale").read())
        return (float(open(XADC + "/in_temp0_raw").read()) + off) * scl / 1000.0
    except Exception:
        return None


class _RU(object):
    ru_nivcsw = ru_nvcsw = ru_minflt = ru_majflt = 0


def rusage():
    return resource.getrusage(resource.RUSAGE_SELF) if resource else _RU()


class Abort(Exception):
    pass


def _raise(msg):
    def h(*_):
        raise Abort(msg)
    return h


# ------------------------------------------------------------------ 24-bit unpacking
def unpack24_numpy(src, dst):
    """Packed signed 24-bit little endian -> int32, exact (sign-extended)."""
    b = np.frombuffer(src, dtype=np.uint8).reshape(-1, 3)
    v = b[:, 0].astype(np.int32)
    v |= b[:, 1].astype(np.int32) << 8
    v |= b[:, 2].astype(np.int8).astype(np.int32) << 16
    dst[:] = v


def load_unpack24_c(path):
    import ctypes
    lib = ctypes.CDLL(path)
    lib.unpack24.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.unpack24.restype = None
    tmp = np.empty(WORDS, dtype=np.int32)       # cached scratch, then one copy to the DMA buffer

    def f(src, dst):
        n = len(dst)
        s = np.frombuffer(src, dtype=np.uint8)
        lib.unpack24(s.ctypes.data, tmp.ctypes.data, n)
        dst[:] = tmp[:n]
    return f


# ------------------------------------------------------------------ backends
class HwBackend:
    """Thin wrapper over the deployed driver's HardwareBackend; same calls, same checks."""

    def __init__(self, bit, vote_k, fastreg):
        from fault_classifier import HardwareBackend
        self.be = HardwareBackend(bit, wait_timeout=10.0)
        if not self.be.has_hw_class:
            raise RuntimeError("overlay has no pred_class register")
        self.has_vote = bool(self.be.has_vote)
        if self.has_vote:
            self.be.set_vote_k(vote_k)
        self.inbuf = self.be._in
        self.send, self.recv = self.be.dma.sendchannel, self.be.dma.recvchannel
        self.fastreg = fastreg
        if fastreg:
            self.arr = self.be.ip.mmio.array             # PYNQ's own uint32 view of the IP
            b = self.be
            self.o = [None if x is None else x >> 2 for x in
                      (b.class_vld_offset, b.class_reg_offset, b.vote_class_vld_offset,
                       b.vote_count_vld_offset, b.vote_class_offset, b.vote_count_offset)]

    def start(self, idx):
        self.recv.transfer(self.be._out)                  # arm S2MM first (as the driver does)
        self.send.transfer(self.inbuf)

    def send_idle(self):
        return self.send.idle

    def recv_idle(self):
        return self.recv.idle

    def finish_send(self):
        self.send.wait()                                  # returns at once; keeps PYNQ semantics

    def finish(self):
        self.recv.wait()
        logits = [int(v) for v in self.be._out]
        ref = int(np.argmax(logits))
        if self.fastreg:
            a, o = self.arr, self.o
            if o[0] is not None and not (int(a[o[0]]) & 1):
                raise RuntimeError("pred_class ap_vld not set")
            hw = int(a[o[1]]) & 0xFFFFFFFF
            vc = vn = -1
            if self.has_vote:
                for j in (2, 3):
                    if o[j] is not None and not (int(a[o[j]]) & 1):
                        raise RuntimeError("vote ap_vld not set")
                vc, vn = int(a[o[4]]) & 0xFFFFFFFF, int(a[o[5]]) & 0xFFFFFFFF
        else:
            hw = self.be.read_hw_class()
            vc, vn = self.be.read_vote() if self.has_vote else (-1, -1)
        if hw != ref:
            raise RuntimeError("FPGA pred_class=%d != argmax(%s)" % (hw, logits))
        return hw, logits, vc, vn


class SimBackend:
    """PC tests only: reference logits after sim_ms; vote by the Python reference."""

    def __init__(self, ref_path, vote_k, sim_ms):
        self.ref = {}
        for line in open(ref_path):
            v = line.split()
            self.ref[int(v[0])] = ([int(x) for x in v[1:5]], int(v[5]))
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
        from host.temporal_vote import TemporalVote
        self.vote, self.vote_k, self.sim = TemporalVote(), vote_k, sim_ms / 1e3
        self.has_vote = True
        self.inbuf = np.zeros(WORDS, dtype=np.int32)
        self.t0, self.idx, self.inputs = None, None, []

    def start(self, idx):
        self.t0, self.idx = time.perf_counter(), idx
        self.inputs.append(self.inbuf.copy())             # tests verify the reconstructed tensor

    def send_idle(self):
        return time.perf_counter() - self.t0 > 0.0004

    def recv_idle(self):
        return time.perf_counter() - self.t0 > self.sim

    def finish_send(self):
        pass

    def finish(self):
        lg, c = self.ref[self.idx]
        vc, vn = self.vote.push(c, self.vote_k)
        return c, lg, vc, vn


# ------------------------------------------------------------------ server
def opts(argv):
    d = {"unpack": "numpy", "busy_poll": "0", "idle_poll_ms": "0", "tx_nudge_us": "0", "ack_probe": "0", "quickack": "0", "rcvbuf": "0",
         "fastreg": "0", "mlock": "0", "gcoff": "0", "backend": "hw", "ref": "", "sim_ms": "16.1"}
    for a in argv:
        k, v = a.split("=", 1)
        if k not in d:
            raise SystemExit("unknown option %s" % k)
        d[k] = v
    return d


def send_all(conn, data):
    view, off = memoryview(data), 0
    while off < len(view):
        try:
            off += conn.send(view[off:])
        except BlockingIOError:
            select.select([], [conn], [], 1.0)


def main():
    bit, port, cpu, prio, out, vote_k = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                         int(sys.argv[4]), sys.argv[5], int(sys.argv[6]))
    o = opts(sys.argv[7:])
    os.makedirs(out)
    hw = o["backend"] == "hw"
    bit_sha = hashlib.sha256(open(bit, "rb").read()).hexdigest() if hw else "0" * 64
    t0c = temp_c()
    if hw and (t0c is None or t0c >= STOP_C):
        print("ABORT temperature gate %s" % t0c, flush=True)
        sys.exit(5)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if int(o["rcvbuf"]):
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, int(o["rcvbuf"]))
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    srv.settimeout(300)
    print("LISTEN port=%d bit_sha256=%s temp=%s opts=%s" % (port, bit_sha, t0c, o), flush=True)
    if hw:
        signal.signal(signal.SIGTERM, _raise("SIGTERM (guard or operator)"))
        be = HwBackend(bit, vote_k, o["fastreg"] == "1")
    else:
        be = SimBackend(o["ref"], vote_k, float(o["sim_ms"]))
    try:
        conn, peer = srv.accept()
    except socket.timeout:
        print("ABORT no client", flush=True)
        sys.exit(6)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    busy = int(o["busy_poll"])
    if busy:
        conn.setsockopt(socket.SOL_SOCKET, SO_BUSY_POLL, busy)
    quickack = o["quickack"] == "1"
    idle_s = float(o["idle_poll_ms"]) / 1e3
    tx_nudge_s = float(o["tx_nudge_us"]) / 1e6
    nudge_due = None
    ack_probe = o["ack_probe"] == "1" and hasattr(os, "sched_setaffinity")
    SIOCOUTQ = 0x5411
    outq_buf = bytearray(4)
    ack_pending = None                 # row index waiting for its ACK
    acks = {}
    idle_since = None
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(prio))
    mlock_rc = None
    if o["mlock"] == "1":
        import ctypes
        mlock_rc = ctypes.CDLL("libc.so.6", use_errno=True).mlockall(3)   # MCL_CURRENT|MCL_FUTURE
    unpack = unpack24_numpy
    if o["unpack"] == "c":
        unpack = load_unpack24_c(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "libunpack24.so"))
    send_all(conn, b"K" + bit_sha.encode())

    # hello: payload format and chunking are fixed for the run
    conn.settimeout(30)
    hb = b""
    while len(hb) < 1 + HELLO.size:
        c = conn.recv(1 + HELLO.size - len(hb))
        if not c:
            raise SystemExit("no hello")
        hb += c
    if hb[:1] != b"H":
        raise SystemExit("bad hello %r" % hb[:1])
    fmt, csamp, n_total = HELLO.unpack(hb[1:])
    bps = 4 if fmt == 0 else 3                           # bytes per value on the wire
    n_chunks = SAMPLES // csamp
    cwords = csamp * CH
    cbytes = cwords * bps
    conn.setblocking(False)
    print("META peer=%s fmt=%s chunk_samples=%d n_chunks=%d n_total=%d vote=%s mlock_rc=%s"
          % (peer[0], "p24" if fmt else "i32", csamp, n_chunks, n_total, be.has_vote, mlock_rc),
          flush=True)

    inview = memoryview(be.inbuf.view(np.uint8)) if fmt == 0 else None
    stage = bytearray(cbytes)                            # p24 staging (cached memory)
    stage_v = memoryview(stage)
    hdr = bytearray(1 + CHDR.size)
    hdr_v = memoryview(hdr)

    # receive state machine
    st, need, got = "tag", 1, 0
    cur_seq = cur_idx = cur_chunk = None
    expect_seq, expect_chunk = 0, 0
    fill = None                 # window being assembled: [seq, idx, t_first_rx, t_last_hdr, flags]
    ready = None                # assembled window waiting for the DMA (same fields + t_last_rx)
    in_free = True              # input DMA buffer may be written
    inflight = None             # window on the FPGA: dict
    rows, errors, aborted, quit_seen = [], 0, None, False
    rows_append = rows.append
    maxt = t0c
    ru0 = rusage()
    cpu0 = time.process_time()
    if o["gcoff"] == "1":
        gc.collect()
        gc.disable()
    pc = time.perf_counter
    try:
        while True:
            if ack_pending is not None:
                fcntl.ioctl(conn.fileno(), SIOCOUTQ, outq_buf)
                if struct.unpack("<i", outq_buf)[0] == 0:
                    acks[ack_pending] = pc()
                    ack_pending = None
            if nudge_due is not None and pc() >= nudge_due:
                send_all(conn, b"N")
                nudge_due = None
            # ---- DMA progress ------------------------------------------------------
            if inflight is not None:
                if inflight["phase"] == 0 and be.send_idle():
                    be.finish_send()
                    inflight["t_sd"] = pc()
                    inflight["phase"] = 1
                    in_free = True                       # MM2S consumed the whole window
                if inflight["phase"] == 1 and be.recv_idle():
                    t_done = pc()
                    c, lg, vc, vn = be.finish()
                    t_vote = pc()
                    w = inflight
                    t_tx = pc()
                    rec = RES.pack(w["seq"], w["idx"], c, vc, vn, lg[0], lg[1], lg[2], lg[3],
                                   w["t_first"], w["t_lhdr"], w["t_lrx"], w["t_start"], w["t_sd"],
                                   t_done, t_vote, t_tx, n_chunks, w["flags"])
                    send_all(conn, b"R" + rec)
                    if tx_nudge_s:
                        nudge_due = pc() + tx_nudge_s
                    if ack_probe:
                        ack_pending = len(rows)
                    rows_append((w["seq"], w["idx"], c, vc, vn, w["t_first"], w["t_lhdr"],
                                 w["t_lrx"], w["t_start"], w["t_sd"], t_done, t_vote, t_tx))
                    inflight = None
                    if len(rows) % 250 == 0 and hw:
                        tc = temp_c()
                        if tc is not None:
                            maxt = max(maxt, tc)
                            if tc >= STOP_C:
                                aborted = "temperature %.2f" % tc
                                break
            if inflight is None and ready is not None:
                t_start = pc()
                be.start(ready[1])
                inflight = {"seq": ready[0], "idx": ready[1], "t_first": ready[2],
                            "t_lhdr": ready[3], "t_lrx": ready[5], "flags": ready[4],
                            "t_start": t_start, "phase": 0}
                ready, in_free = None, False
                continue
            if quit_seen and inflight is None and ready is None:
                break
            # ---- socket ------------------------------------------------------------
            can_read = in_free and ready is None and not quit_seen
            if not can_read:
                continue                                 # DMA in flight: keep polling it
            try:
                if st == "payload":
                    if fmt == 0:
                        base = (cur_chunk * cwords) * 4
                        n = conn.recv_into(inview[base + got:base + cbytes], cbytes - got)
                    else:
                        n = conn.recv_into(stage_v[got:], cbytes - got)
                else:
                    n = conn.recv_into(hdr_v[got:need], need - got)
            except BlockingIOError:
                if inflight is None:                     # idle: sleep until data arrives
                    wait = idle_s if idle_s else 5.0
                    if nudge_due is not None:
                        wait = max(0.0, min(wait, nudge_due - pc()))
                    r, _, _ = select.select([conn], [], [], wait)
                    if not r and nudge_due is not None:
                        continue                         # wake-up for the pending nudge
                    if r:
                        idle_since = None
                    elif not idle_s:
                        aborted = aborted or "receive timeout (5 s idle)"
                        break
                    else:
                        idle_since = idle_since or pc()
                        if pc() - idle_since > 5.0:
                            aborted = aborted or "receive timeout (5 s idle)"
                            break
                continue
            if n == 0:
                aborted = aborted or "peer closed before Q"
                break
            if quickack:
                conn.setsockopt(socket.IPPROTO_TCP, TCP_QUICKACK, 1)
            got += n
            if got < need:
                continue
            now = pc()
            if st == "tag":
                t = hdr[0]
                if t == ord("C"):
                    st, need, got = "hdr", 1 + CHDR.size, 1
                elif t == ord("N"):
                    got = 0
                elif t == ord("Q"):
                    quit_seen, got = True, 0
                else:
                    aborted = "unexpected tag %r" % t
                    break
            elif st == "hdr":
                seq, idx, ch, nch = CHDR.unpack(bytes(hdr[1:]))
                flags = 0
                if nch != n_chunks or ch >= n_chunks:
                    aborted = "bad chunk header %d/%d" % (ch, nch)
                    break
                if fill is None:
                    if ch != 0:
                        flags |= FLAG_CHUNK_ORDER
                    if seq != expect_seq:
                        flags |= FLAG_SEQ_GAP
                    fill = [seq, idx, now, now, flags]
                elif seq != fill[0] or ch != expect_chunk:
                    aborted = "chunk order: got %d/%d expected %d/%d" % (seq, ch, fill[0], expect_chunk)
                    break
                fill[3] = now
                cur_seq, cur_idx, cur_chunk = seq, idx, ch
                st, need, got = "payload", cbytes, 0
            else:                                        # payload complete
                if fmt == 1:
                    s = cur_chunk * cwords
                    unpack(stage, be.inbuf[s:s + cwords])
                expect_chunk = cur_chunk + 1
                if expect_chunk == n_chunks:
                    t_lrx = pc()
                    ready = fill + [t_lrx]
                    errors += 1 if fill[4] else 0
                    fill, expect_chunk = None, 0
                    expect_seq = cur_seq + 1
                st, need, got = "tag", 1, 0
    except Abort as e:
        aborted = str(e)
    except Exception as e:                               # never hide: record and report
        aborted = "exception: %r" % (e,)
    finally:
        gc.enable()
    cpu_s = time.process_time() - cpu0
    ru1 = rusage()
    try:
        conn.setblocking(True)
        conn.sendall(b"E" + END.pack(len(rows), errors))
    except OSError:
        pass
    a = np.array(rows, dtype=np.float64) if rows else np.zeros((0, 13))
    names = ["seq", "idx", "cls", "vote_class", "vote_count", "t_first_rx", "t_last_hdr",
             "t_last_rx", "t_start", "t_send_done", "t_done", "t_vote", "t_tx"]
    cols = {n: a[:, i] for i, n in enumerate(names)}
    if ack_probe:
        cols["t_ack"] = np.array([acks.get(i, np.nan) for i in range(len(rows))])
    np.savez(os.path.join(out, "server_raw.npz"), **cols)
    if not hw:
        np.save(os.path.join(out, "sim_inputs.npy"), np.array(be.inputs))
    summ = {"tool": "opt_server", "opts": o, "bit": bit, "bit_sha256": bit_sha,
            "processed": len(rows), "errors": errors, "aborted": aborted,
            "fmt": "p24" if fmt else "i32", "chunk_samples": csamp, "n_chunks": n_chunks,
            "has_vote": be.has_vote, "vote_k": vote_k, "mlock_rc": mlock_rc,
            "cpu_s": cpu_s, "involuntary_ctx_switches": ru1.ru_nivcsw - ru0.ru_nivcsw,
            "voluntary_ctx_switches": ru1.ru_nvcsw - ru0.ru_nvcsw,
            "minor_faults": ru1.ru_minflt - ru0.ru_minflt, "major_faults": ru1.ru_majflt - ru0.ru_majflt,
            "temp_c": {"start": t0c, "max": maxt, "end": temp_c()}}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("SUMMARY " + json.dumps(summ), flush=True)
    sys.exit(7 if aborted else 0)


if __name__ == "__main__":
    main()
