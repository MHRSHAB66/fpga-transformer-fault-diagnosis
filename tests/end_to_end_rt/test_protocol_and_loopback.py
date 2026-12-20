"""Protocol consistency between board server and PC client, and a host-only loopback run
against the SIMULATED server (no hardware)."""
import ast
import re
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SERVER = REPO / "tools" / "end_to_end_rt" / "board" / "e2e_rt_server.py"
RUNNER = REPO / "tools" / "end_to_end_rt" / "board" / "rt_stage_runner.py"
RAW = REPO / "artifacts" / "results" / "fpga_rawinput_testset_20261109" / "fpga_testset_raw.i32.gz"
REF = REPO / "artifacts" / "results" / "onchip_preprocess_20261109" / "csim_raw_argmax" / "csim_logits.txt"


def test_board_scripts_parse_and_share_the_result_format():
    for p in (SERVER, RUNNER):
        ast.parse(p.read_text())
    from tools.end_to_end_rt import pc_client, sim_server
    srv_fmt = re.search(r'RES = struct\.Struct\("([^"]+)"\)', SERVER.read_text()).group(1)
    assert srv_fmt == pc_client.RES.format == sim_server.RES.format
    assert pc_client.REC == 1024 * 8 * 4


def test_board_scripts_avoid_python37_only_syntax():
    for p in (SERVER, RUNNER):
        src = p.read_text()
        assert ":=" not in src and "from __future__ import annotations" not in src
        assert "dataclass" not in src


@pytest.mark.skipif(not RAW.exists(), reason="raw test windows not present")
def test_loopback_periodic_run_with_injected_stall(tmp_path):
    from tools.end_to_end_rt import pc_client, sim_server
    ref = pc_client.load_reference(REF)
    ev = threading.Event()
    threading.Thread(target=sim_server.serve, kwargs=dict(
        port=50631, ref=ref, base_ms=8.0, stall_seq=60, stall_ms=60.0, ready_evt=ev),
        daemon=True).start()
    ev.wait(5)
    cfg = pc_client.parser().parse_args([
        "--host", "127.0.0.1", "--port", "50631", "--raw", str(RAW), "--reference", str(REF),
        "--n-unique", "16", "--n-total", "150", "--warmup", "10", "--period-ms", "10",
        "--out", str(tmp_path)])
    s = pc_client.run(cfg)
    assert s["received"] == 150 and s["sequence"]["missing"] == 0
    assert s["outputs_ok"]
    d = s["D_ready_to_result"]["deadline"]
    assert d["integrity_ok"] and d["misses"] >= 1          # the stall must be visible
    assert s["queue_occupancy_pc_max"] >= 2


@pytest.mark.skipif(not RAW.exists(), reason="raw test windows not present")
def test_client_ends_as_aborted_when_the_peer_disappears(tmp_path):
    """Regression (2026-12-20): a dropped connection must end the run as ABORTED, not hang."""
    import socket
    import struct
    from tools.end_to_end_rt import pc_client

    def dying_server(port, ev):
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        ev.set()
        conn, _ = srv.accept()
        conn.sendall(b"K" + b"0" * 64)
        res = pc_client.RES
        for seq in range(5):                       # answer 5 windows, then vanish
            conn.recv(1 + 8 + pc_client.REC, socket.MSG_WAITALL)
            conn.sendall(b"R" + res.pack(seq, seq, 0, 0, 1, 0, 0, 0, 0, *([0.0] * 8), 0, 0))
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        conn.close()                               # RST
        srv.close()
    ev = threading.Event()
    threading.Thread(target=dying_server, args=(50632, ev), daemon=True).start()
    ev.wait(5)
    cfg = pc_client.parser().parse_args([
        "--host", "127.0.0.1", "--port", "50632", "--raw", str(RAW), "--n-unique", "8",
        "--n-total", "60", "--warmup", "0", "--mode", "maxrate", "--receive-timeout-s", "3",
        "--out", str(tmp_path)])
    s = pc_client.run(cfg)
    assert s["aborted"] is not None
    assert s["D_ready_to_result"]["deadline"]["class"] == "INVALID_FOR_ZERO_MISS_CLAIM"
    # a TCP reset may discard results not yet read by the PC (Windows), so at most 5 arrive
    assert 1 <= s["received"] <= 5
