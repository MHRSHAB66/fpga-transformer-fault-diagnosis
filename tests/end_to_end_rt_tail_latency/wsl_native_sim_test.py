"""Linux-only end-to-end test of the native board loop (e2e_native.c) against the register-level
emulator (native_server.py backend=sim). Run inside WSL / any Linux with gcc + numpy:

    python3 tests/end_to_end_rt_tail_latency/wsl_native_sim_test.py

Builds libe2e_native.so into a temp dir, starts the server, streams windows causally in chunks,
receives results over TCP and UDP, and checks: sequence, class/logits vs the reference, vote vs
the Python vote reference, exact reconstruction of every input tensor, identical TCP/UDP records,
and that malformed chunk order aborts the run. Exit code 0 = all checks passed.
"""
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from host.temporal_vote import vote_sequence  # noqa: E402

BOARD = os.path.join(REPO, "tools", "end_to_end_rt_tail_latency", "board")
WIN = os.path.join(REPO, "tmp", "e2e_opt", "windows_4096.i32")
REF = os.path.join(REPO, "artifacts", "results", "onchip_preprocess_20261109", "csim_raw_argmax", "csim_logits.txt")
RES = struct.Struct("<IIbbb4h8dIH")


def load_ref():
    ref = {}
    for line in open(REF):
        v = line.split()
        ref[int(v[0])] = (tuple(int(x) for x in v[1:5]), int(v[5]))
    return ref


def start_server(lib, out, port, extra, n_unique):
    env = dict(os.environ, SIM_WINDOWS=WIN, SIM_N=str(n_unique))
    p = subprocess.Popen([sys.executable, os.path.join(BOARD, "native_server.py"), "none", str(port), "0", "0", out,
                          "5", "backend=sim", "ref=" + REF, "sim_ms=6", "lib=" + lib] + extra,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)
    t0 = time.time()
    while time.time() - t0 < 20:
        line = p.stdout.readline()
        if "LISTEN" in line:
            return p
    raise RuntimeError("server did not start")


def client(port, wins, n_total, chunk, udp_port=0, bad_order=False):
    s = socket.create_connection(("127.0.0.1", port), timeout=30)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    k = b""
    while len(k) < 65:
        k += s.recv(65 - len(k))
    s.sendall(b"H" + struct.pack("<III", 0, chunk, n_total))
    u = None
    udp_recs = {}
    if udp_port:
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        u.settimeout(0.2)
        u.sendto(b"h", ("127.0.0.1", udp_port))

        def urx():
            while True:
                try:
                    b, _ = u.recvfrom(256)
                except socket.timeout:
                    if done.is_set():
                        return
                    continue
                if b[:1] == b"U":
                    udp_recs[RES.unpack(b[1:1 + RES.size])[0]] = b[1:1 + RES.size]
        done = threading.Event()
        threading.Thread(target=urx, daemon=True).start()
    recs, order, end = {}, [], [None]

    def rx():
        buf = b""
        while True:
            try:
                c = s.recv(65536)
            except OSError:
                return
            if not c:
                return
            buf += c
            while buf:
                if buf[:1] == b"R" and len(buf) >= 1 + RES.size:
                    v = RES.unpack(buf[1:1 + RES.size])
                    recs[v[0]] = buf[1:1 + RES.size]
                    order.append(v[0])
                    buf = buf[1 + RES.size:]
                elif buf[:1] == b"E" and len(buf) >= 9:
                    end[0] = struct.unpack("<II", buf[1:9])
                    return
                else:
                    break
    t = threading.Thread(target=rx, daemon=True)
    t.start()
    nch = 1024 // chunk
    P = 0.02048
    T0 = time.perf_counter() + 0.2
    for kk in range(n_total):
        w = wins[kk % len(wins)]
        for j in range(nch):
            if bad_order and kk == 3 and j == 1:
                continue                                    # drop a chunk: must abort
            avail = T0 + kk * P + (j + 1) * chunk / 50000.0
            while time.perf_counter() < avail:
                time.sleep(0.0002)
            payload = w[j * chunk * 8:(j + 1) * chunk * 8].astype("<i4").tobytes()
            try:
                s.sendall(b"C" + struct.pack("<IIHH", kk, kk % len(wins), j, nch) + payload)
            except OSError:
                break
    try:
        s.sendall(b"Q")
    except OSError:
        pass
    t.join(timeout=20)
    if u:
        time.sleep(0.3)
        done.set()
    return recs, order, end[0], udp_recs


def main():
    tmp = tempfile.mkdtemp()
    lib = os.path.join(tmp, "libe2e_native.so")
    subprocess.check_call(["gcc", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", lib,
                           os.path.join(BOARD, "e2e_native.c")])
    wins = np.fromfile(WIN, dtype="<i4", count=16 * 8192).reshape(16, 8192)
    ref = load_ref()
    ok = True
    for chunk, udp in ((1024, 0), (64, 50891), (32, 0)):
        out = os.path.join(tmp, "out_%d" % chunk)
        port = 50880 + chunk % 7
        p = start_server(lib, out, port, ["ack_probe=1", "idle_poll_ms=0.25"] +
                         (["udp_port=%d" % udp] if udp else []), 16)
        n = 40
        recs, order, end, urecs = client(port, wins, n, chunk, udp)
        p.wait(timeout=30)
        got = sorted(recs)
        c1 = got == list(range(n)) and order == list(range(n))
        c2 = all(tuple(RES.unpack(recs[s])[5:9]) == ref[s % 16][0] and RES.unpack(recs[s])[2] == ref[s % 16][1]
                 for s in got)
        vs = vote_sequence([RES.unpack(recs[s])[2] for s in got], 5)
        c3 = all(RES.unpack(recs[s])[3:5] == v for s, v in zip(got, vs))
        x = np.load(os.path.join(out, "sim_inputs.npy"))
        c4 = len(x) == n and all(np.array_equal(x[i], wins[i % 16]) for i in range(n))
        c5 = (not udp) or (sorted(urecs) == got and all(urecs[s] == recs[s] for s in got))
        z = np.load(os.path.join(out, "server_raw.npz"))
        seen = z["t_ack"] > 0                     # -1: no ACK before the next result (diagnostic only)
        c6 = bool(np.all(z["t_ack"][seen] > z["t_tx"][seen])) and bool(seen.any())
        res = (c1, c2, c3, c4, c5, bool(c6), end)
        print("chunk", chunk, "udp", bool(udp), "seq/outputs/vote/inputs/udp/ack/end:", res)
        ok &= all(res[:6]) and end is not None and end[0] == n
    # malformed chunk order must abort with a reason, never silently continue
    out = os.path.join(tmp, "out_bad")
    p = start_server(lib, out, 50899, [], 16)
    client(50899, wins, 8, 512, bad_order=True)
    p.wait(timeout=30)
    import json
    summ = json.load(open(os.path.join(out, "summary.json")))
    c7 = bool(summ["aborted"]) and "chunk order" in summ["aborted"] and p.returncode == 7
    print("bad chunk order aborts:", c7, summ["aborted"])
    ok &= c7
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
