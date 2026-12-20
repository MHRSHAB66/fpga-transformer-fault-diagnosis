"""Correctness tests for the end-to-end optimization tools (host-only; the board is simulated
where needed -- these tests never stand in for hardware evidence)."""
import ast
import json
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
OPT = REPO / "tools" / "end_to_end_rt_optimization"
SERVER = OPT / "board" / "opt_server.py"
CPP = OPT / "pc_native" / "rt_client.cpp"
EXE = OPT / "pc_native" / "rt_client.exe"
WIN = REPO / "tmp" / "e2e_opt" / "windows_4096.i32"
REF = REPO / "artifacts" / "results" / "onchip_preprocess_20261109" / "csim_raw_argmax" / "csim_logits.txt"

sys.path.insert(0, str(OPT / "board"))
import opt_server  # noqa: E402


def _pack24(a):
    u = a.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
    return u.tobytes()


EDGES = np.array([0, 1, -1, 2 ** 23 - 1, -(2 ** 23), 123456, -654321, 0x7FFF00, -0x7FFF00], dtype=np.int32)


def test_unpack24_numpy_is_exact_on_edges_and_random():
    rng = np.random.default_rng(0)
    x = np.concatenate([EDGES, rng.integers(-(2 ** 23), 2 ** 23, 8192 * 4, dtype=np.int32)])
    out = np.empty_like(x)
    opt_server.unpack24_numpy(_pack24(x), out)
    assert np.array_equal(out, x)


def test_unpack24_c_matches_numpy(tmp_path):
    lib = tmp_path / "unpack24.dll"
    r = subprocess.run(["gcc", "-O2", "-shared", "-o", str(lib), str(OPT / "board" / "unpack24.c")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("no C compiler: " + r.stderr[:200])
    f = opt_server.load_unpack24_c(str(lib))
    rng = np.random.default_rng(1)
    for n in (8192, 1024, 512):
        x = np.concatenate([EDGES, rng.integers(-(2 ** 23), 2 ** 23, n - len(EDGES), dtype=np.int32)])
        out = np.empty_like(x)
        f(_pack24(x), out)
        assert np.array_equal(out, x)


def test_dataset_prefix_is_representable_in_24_bits():
    if not WIN.exists():
        pytest.skip("windows file not prepared")
    a = np.fromfile(WIN, dtype="<i4")
    assert a.min() >= -(2 ** 23) and a.max() <= 2 ** 23 - 1


def test_formats_agree_between_server_client_and_analyzer():
    from tools.end_to_end_rt_optimization import analyze
    assert opt_server.RES.format == analyze.RES.format
    assert opt_server.RES.size == 89
    src = CPP.read_text()
    assert "RES_SIZE = 4 + 4 + 1 + 1 + 1 + 8 + 64 + 4 + 2" in src
    assert opt_server.CHDR.size + 1 == 13 and "hdr_bytes = 1 + 12" in src
    assert opt_server.HELLO.size == 12
    assert len(analyze.PC_COLS) == 7 and "PC_N };" in src


def test_board_server_is_python36_compatible():
    src = SERVER.read_text()
    ast.parse(src)
    assert ":=" not in src and "dataclass" not in src and "from __future__ import annotations" not in src


def _start_sim_server(tmp_path, port, extra=()):
    log = open(tmp_path / "server.log", "w")
    p = subprocess.Popen([sys.executable, str(SERVER), "none", str(port), "0", "0", str(tmp_path / "out"),
                          "5", "backend=sim", "ref=%s" % REF, "sim_ms=8"] + list(extra),
                         stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
    for _ in range(100):
        if "LISTEN" in (tmp_path / "server.log").read_text():
            break
        time.sleep(0.05)
    return p


@pytest.mark.skipif(not (EXE.exists() and WIN.exists()), reason="native client or windows not built")
@pytest.mark.parametrize("chunk,fmt", [(1024, "i32"), (128, "p24"), (64, "i32")])
def test_native_client_loopback_reconstructs_inputs_and_outputs(tmp_path, chunk, fmt):
    from tools.end_to_end_rt_optimization.analyze import analyze
    port = 50720 + chunk % 97
    p = _start_sim_server(tmp_path, port)
    r = subprocess.run([str(EXE), "127.0.0.1", str(port), str(WIN), "32", "120", str(chunk), fmt, "0", "300",
                        "normal", str(tmp_path / "client")], capture_output=True, text=True, timeout=60)
    p.wait(timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    rep, D, P, B = analyze(tmp_path, REF, warmup=10)
    assert rep["received"] == 120 and rep["sequence"]["missing"] == 0
    assert rep["sequence"]["out_of_order"] == 0 and rep["sequence"]["duplicates"] == 0
    assert rep["outputs"]["all_equal"]
    w = np.fromfile(WIN, dtype="<i4").reshape(-1, 8192)
    x = np.load(tmp_path / "out" / "sim_inputs.npy")
    z = np.load(tmp_path / "out" / "server_raw.npz")
    assert all(np.array_equal(x[i], w[int(z["idx"][i])]) for i in range(len(x)))
    # causality: the last chunk is never sent before the window is complete
    assert np.all(P["last_ss"][np.isfinite(P["last_ss"])] >= P["R"][np.isfinite(P["last_ss"])])
    assert np.all(P["first_ss"] >= P["A"] + chunk / 50000.0 - 1e-9)


def _hello_client(port, fmt=0, chunk=512, n=4):
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    k = b""
    while len(k) < 65:
        k += s.recv(65 - len(k))
    s.sendall(b"H" + struct.pack("<III", fmt, chunk, n))
    return s


def test_server_aborts_on_chunk_order_violation(tmp_path):
    p = _start_sim_server(tmp_path, 50740)
    s = _hello_client(50740)
    payload = b"\0" * (512 * 8 * 4)
    s.sendall(b"C" + struct.pack("<IIHH", 0, 0, 0, 2) + payload)
    s.sendall(b"C" + struct.pack("<IIHH", 1, 1, 0, 2) + payload)    # window 0 chunk 1 missing
    p.wait(timeout=30)
    s.close()
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summ["aborted"] and "chunk order" in summ["aborted"]
    assert p.returncode == 7


def test_server_aborts_when_peer_disappears(tmp_path):
    p = _start_sim_server(tmp_path, 50741)
    s = _hello_client(50741)
    s.sendall(b"C" + struct.pack("<IIHH", 0, 0, 0, 2) + b"\0" * 100)
    s.close()
    p.wait(timeout=30)
    summ = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summ["aborted"] and p.returncode == 7
    assert summ["processed"] == 0


def test_client_sources_never_use_realtime_priority_class():
    src = CPP.read_text()
    assert "REALTIME_PRIORITY_CLASS" not in re.sub(r"//.*", "", src)


def test_gui_datagram_layout_matches_client():
    from tools.end_to_end_rt_optimization import gui_monitor
    src = CPP.read_text()
    assert gui_monitor.DG.size == 16 and "char g[16]" in src
    assert "memcpy(g + 4, buf.data() + pos + 9, 3)" in src      # cls, vote_class, vote_count after seq, idx
    assert opt_server.RES.format.startswith("<IIbbb")
