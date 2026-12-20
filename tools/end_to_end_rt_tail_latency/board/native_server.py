#!/usr/bin/env python3
"""PC -> board -> PC server whose critical loop runs in C (e2e_native.c; Python 3.6 / PYNQ 2.4).

Python does only the validated setup: overlay load and buffer allocation through the deployed
driver (fault_classifier.HardwareBackend), vote_k, socket accept, hello, scheduling. It then passes
the virtual pointers of PYNQ's own register mappings and DMA buffers to run_loop() and is not
involved again until the run ends. The ctypes call releases the GIL; no Python runs per window.

backend=sim (Linux test machines only): the same C code drives an in-memory register file served
by a Python emulator thread (idle bits, logits, pred_class/vote registers with clear-on-read
ap_vld), so the native loop is tested without hardware.

    python3.6 -u native_server.py <bit> <port> <cpu> <prio> <out_dir> <vote_k> [key=value ...]
options: idle_poll_ms, busy_poll, ack_probe, mlock, udp_port (0 = TCP only), udp_order
         (0 alternate, 1 TCP first, 2 UDP first, 3 UDP only), backend=hw|sim, ref, sim_ms, lib
Exit: 0 ok, 5 temperature, 6 no client, 7 aborted.
"""
import ctypes
import hashlib
import json
import os
import socket
import struct
import sys
import threading
import time

import numpy as np

STOP_C = 75.0
NCOL = 20
HELLO = struct.Struct("<III")
XADC = "/sys/bus/iio/devices/iio:device0"
SO_BUSY_POLL = 46
COLS = ["seq", "idx", "cls", "vote_class", "vote_count", "l0", "l1", "l2", "l3", "t_first_rx", "t_last_hdr",
        "t_last_rx", "t_start", "t_send_done", "t_done", "t_vote", "t_tx", "t_tx_end", "t_ack", "flags"]


class Cfg(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int), ("udp_fd", ctypes.c_int), ("udp_ip_be", ctypes.c_uint32),
                ("udp_port_be", ctypes.c_uint16), ("n_chunks", ctypes.c_int), ("cwords", ctypes.c_int),
                ("inbuf", ctypes.c_void_p), ("in_phys", ctypes.c_uint32), ("in_bytes", ctypes.c_uint32),
                ("outbuf", ctypes.c_void_p), ("out_phys", ctypes.c_uint32), ("out_bytes", ctypes.c_uint32),
                ("dma", ctypes.c_void_p), ("ip", ctypes.c_void_p),
                ("class_vld", ctypes.c_int), ("class_reg", ctypes.c_int), ("vc_vld", ctypes.c_int),
                ("vn_vld", ctypes.c_int), ("vc_reg", ctypes.c_int), ("vn_reg", ctypes.c_int),
                ("has_vote", ctypes.c_int), ("idle_poll_s", ctypes.c_double), ("dma_timeout_s", ctypes.c_double),
                ("start_guard_s", ctypes.c_double), ("ack_probe", ctypes.c_int), ("udp_tcp_order", ctypes.c_int),
                ("udp_fd2", ctypes.c_int), ("udp2_ip_be", ctypes.c_uint32), ("udp2_port_be", ctypes.c_uint16)]


def temp_c():
    try:
        off = float(open(XADC + "/in_temp0_offset").read())
        scl = float(open(XADC + "/in_temp0_scale").read())
        return (float(open(XADC + "/in_temp0_raw").read()) + off) * scl / 1000.0
    except Exception:
        return None


def opts(argv):
    d = {"idle_poll_ms": "0", "busy_poll": "0", "ack_probe": "0", "mlock": "0", "udp_port": "0",
         "udp_order": "0", "udp_flows": "1", "backend": "hw", "ref": "", "sim_ms": "16.1", "lib": "", "dma_timeout_ms": "100",
         "start_guard_us": "200"}
    for a in argv:
        k, v = a.split("=", 1)
        if k not in d:
            raise SystemExit("unknown option %s" % k)
        d[k] = v
    return d


def nz(x):
    return -1 if x is None else int(x)


class HwSetup(object):
    def __init__(self, bit, vote_k):
        from fault_classifier import HardwareBackend
        self.be = be = HardwareBackend(bit, wait_timeout=10.0)
        if not be.has_hw_class:
            raise RuntimeError("overlay has no pred_class register")
        self.has_vote = bool(be.has_vote)
        if self.has_vote:
            be.set_vote_k(vote_k)
        for b in (be._in, be._out):
            if getattr(b, "cacheable", 0):
                raise RuntimeError("cacheable DMA buffer: native loop would need cache maintenance")
        self.inbuf, self.outbuf = be._in, be._out
        self.in_phys, self.out_phys = int(be._in.physical_address), int(be._out.physical_address)
        self.dma_arr, self.ip_arr = be.dma.mmio.array, be.ip.mmio.array
        self.offs = (nz(be.class_vld_offset), nz(be.class_reg_offset), nz(be.vote_class_vld_offset),
                     nz(be.vote_count_vld_offset), nz(be.vote_class_offset), nz(be.vote_count_offset))
        self.inputs = None

    def stop(self):
        pass


class SimSetup(object):
    """Register-level emulator of axi_dma_0 + transformer_top_0 for host tests (not hardware)."""
    MM2S, S2MM = 0x00, 0x30
    OFFS = (0x80, 0x84, 0x90, 0x94, 0x98, 0x9C)   # class_vld, class, vc_vld, vn_vld, vc, vn

    def __init__(self, ref_path, vote_k, sim_ms):
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.abspath(os.path.join(here, "..", "..", "..")))
        from host.temporal_vote import TemporalVote
        self.ref = {}
        for line in open(ref_path):
            v = line.split()
            self.ref[int(v[0])] = ([int(x) for x in v[1:5]], int(v[5]))
        self.vote, self.k, self.sim = TemporalVote(), vote_k, sim_ms / 1e3
        self.has_vote = True
        self.inbuf = np.zeros(1024 * 8, dtype=np.int32)
        self.outbuf = np.zeros(4, dtype=np.int32)
        self.in_phys, self.out_phys = 0x1000000, 0x2000000
        self.dma_arr = np.zeros(32, dtype=np.uint32)
        self.ip_arr = np.zeros(64, dtype=np.uint32)
        self.dma_arr[1] = 2            # running, idle bit not yet meaningful before first transfer
        self.dma_arr[(0x30 + 4) >> 2] = 2
        self.offs = self.OFFS
        self.inputs = []
        self.lookup = {}               # in-buffer content hash -> window index (sim only)
        self.stop_evt = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def register_windows(self, windows):
        for i, w in enumerate(windows):
            self.lookup[w.tobytes()] = i

    def _run(self):
        d, ip = self.dma_arr, self.ip_arr
        while not self.stop_evt.is_set():
            if d[(0x30 + 0x28) >> 2] and d[0x28 >> 2]:          # both lengths written: started
                d[(0x30 + 4) >> 2] = 0
                d[4 >> 2] = 0
                t0 = time.perf_counter()
                data = self.inbuf.copy()
                d[0x28 >> 2] = 0
                d[(0x30 + 0x28) >> 2] = 0
                while time.perf_counter() - t0 < 0.0004:
                    pass
                d[4 >> 2] = 2                                  # MM2S idle
                self.inputs.append(data)
                idx = self.lookup.get(data.tobytes(), -1)
                lg, c = self.ref[idx] if idx >= 0 else ([0, 0, 0, 0], 0)
                vc, vn = self.vote.push(c, self.k)
                while time.perf_counter() - t0 < self.sim:
                    time.sleep(0.0002)
                self.outbuf[:] = lg
                ip[0x84 >> 2], ip[0x80 >> 2] = c, 1
                ip[0x98 >> 2], ip[0x90 >> 2] = vc, 1
                ip[0x9C >> 2], ip[0x94 >> 2] = vn, 1
                d[(0x30 + 4) >> 2] = 2                         # S2MM idle
            else:
                time.sleep(0.00005)

    def stop(self):
        self.stop_evt.set()


def main():
    bit, port, cpu, prio, out, vote_k = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                                         sys.argv[5], int(sys.argv[6]))
    o = opts(sys.argv[7:])
    os.makedirs(out)
    hw = o["backend"] == "hw"
    here = os.path.dirname(os.path.abspath(__file__))
    lib = ctypes.CDLL(o["lib"] or os.path.join(here, "libe2e_native.so"))
    lib.run_loop.restype = ctypes.c_int
    lib.run_loop.argtypes = [ctypes.POINTER(Cfg), ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                             ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    bit_sha = hashlib.sha256(open(bit, "rb").read()).hexdigest() if hw else "0" * 64
    t0c = temp_c()
    if hw and (t0c is None or t0c >= STOP_C):
        print("ABORT temperature gate %s" % t0c, flush=True)
        sys.exit(5)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    srv.settimeout(300)
    print("LISTEN port=%d bit_sha256=%s temp=%s opts=%s" % (port, bit_sha, t0c, o), flush=True)
    setup = HwSetup(bit, vote_k) if hw else SimSetup(o["ref"], vote_k, float(o["sim_ms"]))
    try:
        conn, peer = srv.accept()
    except socket.timeout:
        print("ABORT no client", flush=True)
        sys.exit(6)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if int(o["busy_poll"]):
        conn.setsockopt(socket.SOL_SOCKET, SO_BUSY_POLL, int(o["busy_poll"]))
    udp = None
    if int(o["udp_port"]):
        # results go back to the source address of the PC's UDP hello, so the PC needs no
        # inbound firewall rule (stateful reply traffic); keep-alives from the PC are ignored
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.bind(("0.0.0.0", int(o["udp_port"])))
    udp2 = None
    if udp and o["udp_flows"] == "2":                  # second flow: board source port udp_port + 1
        udp2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp2.bind(("0.0.0.0", int(o["udp_port"]) + 1))
    if hw:
        os.sched_setaffinity(0, {cpu})
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(prio))
    mlock_rc = None
    if o["mlock"] == "1":
        mlock_rc = ctypes.CDLL("libc.so.6", use_errno=True).mlockall(3)
    conn.sendall(b"K" + bit_sha.encode())
    conn.settimeout(30)
    hb = b""
    while len(hb) < 1 + HELLO.size:
        c = conn.recv(1 + HELLO.size - len(hb))
        if not c:
            raise SystemExit("no hello")
        hb += c
    fmt, csamp, n_total = HELLO.unpack(hb[1:])
    if hb[:1] != b"H" or fmt != 0 or 1024 % csamp:
        raise SystemExit("unsupported hello (native loop: int32 payload only)")
    udp_peer = None
    if udp:
        udp.settimeout(10)
        while True:
            b, udp_peer = udp.recvfrom(64)
            if b[:1] == b"h":
                break
        udp.setblocking(False)
    udp2_peer = None
    if udp2:
        udp2.settimeout(10)
        while True:
            b, udp2_peer = udp2.recvfrom(64)
            if b[:1] == b"h":
                break
        udp2.setblocking(False)
    conn.setblocking(False)
    if not hw:
        wins = np.fromfile(os.environ["SIM_WINDOWS"], dtype="<i4").reshape(-1, 8192)[:int(os.environ.get("SIM_N", "64"))]
        setup.register_windows(wins)
    rows = np.zeros((n_total + 16, NCOL), dtype=np.float64)
    cfg = Cfg()
    cfg.fd = conn.fileno()
    cfg.udp_fd = udp.fileno() if udp else -1
    cfg.udp_ip_be = struct.unpack("<I", socket.inet_aton(udp_peer[0]))[0] if udp else 0
    cfg.udp_port_be = socket.htons(udp_peer[1]) if udp else 0
    cfg.n_chunks, cfg.cwords = 1024 // csamp, csamp * 8
    cfg.inbuf, cfg.in_phys, cfg.in_bytes = setup.inbuf.ctypes.data, setup.in_phys, setup.inbuf.nbytes
    cfg.outbuf, cfg.out_phys, cfg.out_bytes = setup.outbuf.ctypes.data, setup.out_phys, setup.outbuf.nbytes
    cfg.dma, cfg.ip = setup.dma_arr.ctypes.data, setup.ip_arr.ctypes.data
    (cfg.class_vld, cfg.class_reg, cfg.vc_vld, cfg.vn_vld, cfg.vc_reg, cfg.vn_reg) = setup.offs
    cfg.has_vote = int(setup.has_vote)
    cfg.idle_poll_s = float(o["idle_poll_ms"]) / 1e3
    cfg.dma_timeout_s = float(o["dma_timeout_ms"]) / 1e3 if hw else 5.0
    cfg.start_guard_s = float(o["start_guard_us"]) / 1e6 if hw else 0.05
    cfg.ack_probe = int(o["ack_probe"])
    cfg.udp_tcp_order = int(o["udp_order"])
    cfg.udp_fd2 = udp2.fileno() if udp2 else -1
    cfg.udp2_ip_be = struct.unpack("<I", socket.inet_aton(udp2_peer[0]))[0] if udp2 else 0
    cfg.udp2_port_be = socket.htons(udp2_peer[1]) if udp2 else 0
    err = ctypes.create_string_buffer(256)
    quit_seen, perr = ctypes.c_int(0), ctypes.c_int(0)
    print("META peer=%s chunk_samples=%d n_total=%d vote=%s mlock_rc=%s udp=%s" %
          (peer[0], csamp, n_total, setup.has_vote, mlock_rc, udp_peer), flush=True)
    t_cpu0, t_w0 = time.process_time(), time.perf_counter()
    rc = lib.run_loop(ctypes.byref(cfg), rows.ctypes.data, rows.shape[0], err, 256,
                      ctypes.byref(quit_seen), ctypes.byref(perr))
    cpu_s, wall_s = time.process_time() - t_cpu0, time.perf_counter() - t_w0
    setup.stop()
    n = rc if rc >= 0 else -1 - rc
    aborted = err.value.decode() if rc < 0 else None
    try:
        conn.setblocking(True)
        conn.sendall(b"E" + struct.pack("<II", n, perr.value))
    except OSError:
        pass
    r = rows[:n]
    np.savez(os.path.join(out, "server_raw.npz"), **{c: r[:, i] for i, c in enumerate(COLS)})
    if not hw:
        np.save(os.path.join(out, "sim_inputs.npy"), np.array(setup.inputs))
    summ = {"tool": "native_server", "opts": o, "bit": bit, "bit_sha256": bit_sha, "processed": n,
            "errors": perr.value, "aborted": aborted, "chunk_samples": csamp, "n_chunks": 1024 // csamp,
            "has_vote": setup.has_vote, "vote_k": vote_k, "mlock_rc": mlock_rc, "cpu_s": cpu_s, "wall_s": wall_s,
            "flags_idle_never_low": int(np.sum((r[:, COLS.index("flags")].astype(int) & 12) > 0)) if n else 0,
            "temp_c": {"start": t0c, "end": temp_c()}}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("SUMMARY " + json.dumps(summ), flush=True)
    sys.exit(7 if aborted else 0)


if __name__ == "__main__":
    main()
