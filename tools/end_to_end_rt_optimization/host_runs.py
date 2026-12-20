"""HOST-ONLY runs: real PC (native client, TCP stack, optional GUI process) against the SIMULATED
board server on localhost (opt_server backend=sim, 16.1 ms = measured V3 board median). They
characterise the PC side only and are never hardware evidence.

    python -m tools.end_to_end_rt_optimization.host_runs --tag gui_full --n 3000 --chunk 1024 --gui
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tools.end_to_end_rt import analysis as A

REPO = Path(__file__).resolve().parents[2]
OPT = REPO / "tools" / "end_to_end_rt_optimization"
OUT = REPO / "artifacts" / "experiments" / "end_to_end_rt_optimization" / "host_only"
REF = REPO / "artifacts" / "results" / "onchip_preprocess_20261109" / "csim_raw_argmax" / "csim_logits.txt"
WIN = REPO / "tmp" / "e2e_opt" / "windows_4096.i32"


def gui_metrics(d):
    z = np.load(d / "gui" / "gui_raw.npz")
    g = json.loads((d / "gui" / "gui_summary.json").read_text())
    ms = lambda x: (x * 1e3)                                       # noqa: E731
    return {"summary": g,
            "rx_to_gui_rx_ms": A.percentiles(ms(z["t_gui_rx"] - z["t_rx"])),
            "rx_to_exec_ms": A.percentiles(ms(z["t_exec"] - z["t_rx"])),
            "rx_to_submit_ms": A.percentiles(ms(z["t_submit"] - z["t_rx"])),
            "exec_to_submit_ms": A.percentiles(ms(z["t_submit"] - z["t_exec"]))}


def gui_e_summary(d, warmup):
    """GUI boundary: window ready (R_k) -> render submitted, for results actually shown; skipped counted."""
    from tools.end_to_end_rt_optimization.analyze import load_run
    g = gui_metrics(d)
    z = np.load(d / "gui" / "gui_raw.npz")
    meta, nn, P2, *_ = load_run(d)
    seqs = z["seq"].astype(int)
    e = (z["t_submit"] - P2["R"][seqs]) * 1e3
    g["E_ready_to_render_submitted"] = A.summarize(e[seqs >= warmup], A.PERIOD_MS)
    return g


def run(tag, n, chunk, fmt, gui, prio, spin, sim_ms=16.1, port=50760):
    from tools.end_to_end_rt_optimization.analyze import analyze, load_run
    d = OUT / ("%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), tag))
    d.mkdir(parents=True)
    srv = subprocess.Popen([sys.executable, str(OPT / "board" / "opt_server.py"), "none", str(port), "0", "0",
                            str(d / "out"), "5", "backend=sim", "ref=%s" % REF, "sim_ms=%s" % sim_ms],
                           stdout=open(d / "server.out", "w"), stderr=subprocess.STDOUT, cwd=str(REPO))
    time.sleep(1.5)
    env = dict(os.environ)
    g = None
    if gui:
        env["RT_GUI_UDP_PORT"] = str(port + 100)
        g = subprocess.Popen([sys.executable, "-m", "tools.end_to_end_rt_optimization.gui_monitor", "--port",
                              str(port + 100), "--out", str(d / "gui")], cwd=str(REPO))
        time.sleep(2.0)
    rc = subprocess.run([str(OPT / "pc_native" / "rt_client.exe"), "127.0.0.1", str(port), str(WIN), "4096",
                         str(n), str(chunk), fmt, "0", spin, prio, str(d / "client")], env=env).returncode
    srv.wait(timeout=60)
    if g:
        g.wait(timeout=60)
    rep, D, P, B = analyze(d, REF, warmup=100)
    res = {"label": "HOST-ONLY PC + SIMULATED board (%.1f ms); not hardware evidence" % sim_ms,
           "client_rc": rc, "chunk": chunk, "fmt": fmt, "prio": prio, "spin": spin,
           "received": rep["received"], "outputs_all_equal": rep["outputs"]["all_equal"],
           "D": rep["D_window_ready_to_result"],
           "release_lateness_ms": rep["stages_ms"]["pc_release_lateness_last_chunk"],
           "network_and_stacks_ms": rep["stages_ms"]["network_and_stacks"], "pc_cpu_s": rep["pc_cpu_s"]}
    if gui:
        res["gui"] = gui_metrics(d)
        # GUI boundary: window ready -> render submitted (only results actually shown)
        z = np.load(d / "gui" / "gui_raw.npz")
        meta, nn, P2, *_ = load_run(d)
        seqs = z["seq"].astype(int)
        e = (z["t_submit"] - P2["R"][seqs]) * 1e3
        keep = seqs >= 100
        res["E_ready_to_render_submitted"] = A.summarize(e[keep], A.PERIOD_MS)
        res["gui_skipped_results"] = int(res["gui"]["summary"]["skipped"])
    (d / "host_run.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("received", "outputs_all_equal")}, default=float),
          "D", {k: round(v, 3) for k, v in res["D"]["latency_ms"].items() if k != "n"},
          "misses", res["D"]["deadline"]["misses"])
    if gui:
        print("E(render submitted)", {k: round(v, 3) for k, v in res["E_ready_to_render_submitted"]["latency_ms"].items()
                                      if k != "n"}, "misses", res["E_ready_to_render_submitted"]["deadline"]["misses"],
              "skipped", res["gui_skipped_results"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--fmt", default="i32")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--prio", default="mmcss")
    ap.add_argument("--spin", default="1000/200")
    ap.add_argument("--port", type=int, default=50760)
    a = ap.parse_args()
    run(a.tag, a.n, a.chunk, a.fmt, a.gui, a.prio, a.spin, port=a.port)


if __name__ == "__main__":
    main()
