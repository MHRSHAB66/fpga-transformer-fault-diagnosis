"""HOST-ONLY / SIMULATED experiments (the board is replaced by sim_server on localhost).

The PC parts (absolute-release sender, TCP stack, Python receiver, Tk GUI, PC load) are
REAL; the board service time is SIMULATED (busy wait 16.1 ms = measured V3 board median).
Results characterise the PC side only and are never hardware evidence.

    python -m tools.end_to_end_rt.host_experiments --out artifacts/experiments/end_to_end_rt/host_only
"""
from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from tools.end_to_end_rt import pc_client, sim_server
from tools.end_to_end_rt.simulate import coordinated_omission_demo

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "artifacts" / "results" / "fpga_rawinput_testset_20261109" / "fpga_testset_raw.i32.gz"
REF = REPO / "artifacts" / "results" / "onchip_preprocess_20261109" / "csim_raw_argmax" / "csim_logits.txt"
CASES = [
    ("sim_periodic", {}, []),
    ("sim_gui", {}, ["--gui"]),
    ("sim_pcload2", {}, ["--pc-load", "2"]),
    ("sim_recovery", {"stall_seq": 1000, "stall_ms": 200.0}, ["--pc-stall-at", "2000",
                                                             "--pc-stall-ms", "200"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    a = ap.parse_args()
    out = Path(a.out)
    ref = pc_client.load_reference(REF)
    res = {"label": "HOST-ONLY PC + SIMULATED board (16.1 ms service); not hardware evidence"}
    for i, (name, srv_kw, cli) in enumerate(CASES):
        ev = threading.Event()
        port = 50650 + i
        threading.Thread(target=sim_server.serve, kwargs=dict(
            port=port, ref=ref, base_ms=16.1, ready_evt=ev, **srv_kw), daemon=True).start()
        ev.wait(5)
        cfg = pc_client.parser().parse_args(
            ["--host", "127.0.0.1", "--port", str(port), "--raw", str(RAW), "--reference", str(REF),
             "--n-unique", "64", "--n-total", str(a.n), "--warmup", "100",
             "--out", str(out / name)] + cli)
        s = pc_client.run(cfg)
        d = s["D_ready_to_result"]
        res[name] = {"D_latency_ms": d["latency_ms"], "D_deadline": d["deadline"],
                     "release_jitter_ms": s["release_jitter_ms"],
                     "network_and_stacks_ms": s["stages_ms"]["network_and_stacks"],
                     "E": s.get("E_ready_to_gui_update"),
                     "gui_update_ms": s["stages_ms"].get("pc_result_to_gui_update"),
                     "queue_occupancy_pc_max": s["queue_occupancy_pc_max"]}
    res["coordinated_omission_demo"] = coordinated_omission_demo()
    (out / "host_experiments.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "D_deadline" in v:
            print(k, "misses", v["D_deadline"]["misses"], "max", round(v["D_latency_ms"]["max"], 2),
                  "E max", round(v["E"]["latency_ms"]["max"], 2) if v["E"] else None)


if __name__ == "__main__":
    main()
