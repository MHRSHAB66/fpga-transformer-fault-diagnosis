"""HOST-ONLY demonstration of the PC-client timestamp artefact found in the 2026-12-20 audit run.

The original Python client (tools/end_to_end_rt/pc_client.py) spin-waits for each absolute release
in its sender thread while holding the GIL; its receiver thread can only stamp a result after the
spin ends (next release) or after the 5 ms switch interval. Here the ORIGINAL client runs against the
ORIGINAL simulated server in a SEPARATE process (so the server cannot share the client's GIL), at a
simulated board time that puts results inside the next release's spin window, with and without the
fix (sys.setswitchinterval(1e-4)). The board is simulated; only the PC measurement is examined.

    python -m tools.end_to_end_rt_optimization.gil_artefact_demo
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "experiments" / "end_to_end_rt_optimization" / "host_only" / "gil_artefact"
RAW = REPO / "artifacts" / "results" / "fpga_rawinput_testset_20261109" / "fpga_testset_raw.i32.gz"
REF = REPO / "artifacts" / "results" / "onchip_preprocess_20261109" / "csim_raw_argmax" / "csim_logits.txt"
SERVE = ("import sys; sys.path.insert(0, r'%s'); from tools.end_to_end_rt import sim_server, pc_client;"
         "sim_server.serve(port=%d, ref=pc_client.load_reference(r'%s'), base_ms=%s)")


def one(tag, port, base_ms, fix, n):
    srv = subprocess.Popen([sys.executable, "-c", SERVE % (REPO, port, REF, base_ms)], cwd=str(REPO))
    time.sleep(2.0)
    code = ("import sys; sys.path.insert(0, r'%s');%s from tools.end_to_end_rt import pc_client;"
            "cfg = pc_client.parser().parse_args(['--host','127.0.0.1','--port','%d','--raw',r'%s',"
            "'--reference',r'%s','--n-unique','64','--n-total','%d','--warmup','100','--out',r'%s']);"
            "pc_client.run(cfg)") % (REPO, " sys.setswitchinterval(1e-4);" if fix else "", port, RAW, REF, n,
                                     OUT / tag)
    subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True)
    srv.wait(timeout=30)
    z = np.load(OUT / tag / "pc_raw.npz")
    w = 100
    lat = (z["t_rx"] - z["t_rel"])[w:] * 1e3
    rx, ss, se = z["t_rx"], z["t_send_start"], z["t_send_end"]
    k = np.arange(w, len(rx) - 1)
    during_next_send = int(np.sum((rx[k] >= ss[k + 1]) & (rx[k] <= se[k + 1] + 2e-4)))
    board = (z["b_tx"] - z["b_hdr"])[w:] * 1e3
    return {"switchinterval_fix": fix, "sim_board_ms": base_ms, "n": int(len(lat)),
            "latency_median_ms": float(np.median(lat)), "latency_p99_ms": float(np.percentile(lat, 99)),
            "misses_20_48": int(np.sum(lat > 20.48)),
            "results_stamped_during_next_send": during_next_send,
            "sim_server_hdr_to_tx_median_ms": float(np.median(board))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # 19.0 ms simulated service + ~0.3 ms loopback puts most results inside the 2 ms spin before
    # the next release (18.48..20.48 ms), as in the physical run
    res = {"label": "HOST-ONLY PC + SIMULATED board; demonstrates a PC measurement artefact",
           "original_client": one("orig", 50781, 19.0, False, 1600),
           "with_switchinterval_fix": one("fixed", 50782, 19.0, True, 1600)}
    (OUT / "gil_artefact.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
