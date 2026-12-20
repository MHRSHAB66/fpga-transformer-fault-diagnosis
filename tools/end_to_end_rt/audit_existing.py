"""Independent re-audit of the existing real-time evidence from the raw timestamp files.

For every run: recompute the response distribution and deadline misses from the raw
per-window timestamps, compare with the numbers the run reported, and record what the run
actually measured (boundary, scheduling, input, pacing, deployment identity).

    python -m tools.end_to_end_rt.audit_existing --out artifacts/experiments/end_to_end_rt/audit
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.end_to_end_rt.analysis import PERIOD_MS, deadline_stats, percentiles, zero_miss_upper_bound, lag1_autocorr

REPO = Path(__file__).resolve().parents[2]
R = REPO / "artifacts" / "results"
BOARD_RAM_BOUNDARY = ("release(k)=t0+k*20.48 ms on board perf_counter -> copy from preloaded RAM "
                      "into DMA buffer -> MM2S -> FPGA (busy-poll wait) -> S2MM -> pred_class "
                      "register read (driver)")

# (tag, raw npz, reported-summary json, version, what is known about the deployment)
BOARD_RUNS = [
    ("R0 V1-argmax SCHED_OTHER 30k", "hard_rt_20261024/R0_normal_prio/remote/out", "V1+argmax",
     "argmax overlay seq256_argmax_review_d55cbdfe469f, BIT ce3c254b (report text)"),
    ("R1 V1-argmax FIFO50/CPU1 30k", "hard_rt_20261024/R1_fifo50_cpu1/remote/out", "V1+argmax",
     "argmax overlay, BIT ce3c254b (report text)"),
    ("R2 V1-argmax FIFO50/CPU1 30k", "hard_rt_20261024/R2_fifo50_cpu1_repeat/remote/out", "V1+argmax",
     "argmax overlay, BIT ce3c254b (report text)"),
    ("L1 V1-argmax FIFO50/CPU1 100k", "hard_rt_20261024/L1_fifo50_cpu1_100k/remote/out", "V1+argmax",
     "argmax overlay, BIT ce3c254b (report text)"),
    ("K1 PREEMPT_RT 30k", "hard_rt_preempt_rt_20261024/K1_rtkernel_fifo50_cpu1/remote/out",
     "V1+argmax", "argmax overlay on PREEMPT_RT kernel (report text)"),
    ("K2 PREEMPT_RT 30k", "hard_rt_preempt_rt_20261024/K2_rtkernel_fifo50_cpu1_repeat/remote/out",
     "V1+argmax", "argmax overlay on PREEMPT_RT kernel (report text)"),
    ("K3 PREEMPT_RT 100k", "hard_rt_preempt_rt_20261024/K3_rtkernel_fifo50_cpu1_100k/remote/out",
     "V1+argmax", "argmax overlay on PREEMPT_RT kernel (report text)"),
    ("V2? raw-core 30k (2026-11-09)", "raw_core_board_rt_20261109_234531/out", "V2 (asserted)",
     "NO run_meta; deployment not recorded with the run"),
    ("V3? vote 30k (2026-11-11 13:37)", "raw_core_board_rt_20261111_133749/out", "V3 (asserted)",
     "NO run_meta; session notes say vote overlay"),
    ("V3? vote endurance-1 300k", "raw_core_board_rt_20261111_141343/out", "V3 (asserted)",
     "NO run_meta; session notes say vote overlay"),
    ("V3? vote endurance-2 1.4M", "raw_core_board_rt_20261111_173322/out", "V3 (asserted)",
     "NO run_meta; reference_check.json text says seq256_vote_z7020_20261110; logits check "
     "cannot distinguish V2 from V3 (vote does not change logits)"),
]
S01 = ["quiet", "cpu0_busy", "mem_copy", "cache_thrash", "sd_io", "net_rx", "combined"]


def board_run(rel_dir):
    d = R / rel_dir if not str(rel_dir).startswith("artifacts") else REPO / rel_dir
    z = np.load(d / "rt_raw.npz")
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    warm = int(summ.get("warmup", 200))
    resp = (z["done"] - z["release"]) * 1e3
    lag = (z["start"] - z["release"]) * 1e3
    core = (z["done"] - z["send_done"]) * 1e3 if "send_done" in z.files else None
    acc = resp[warm:]
    d_stats = deadline_stats(acc, PERIOD_MS)
    rep_miss = summ.get("deadline_misses")
    rep_max = summ.get("response_ms_max")
    return {
        "executed": int(resp.size), "warmup": warm, "accepted": int(acc.size),
        "response_ms": percentiles(acc), "warmup_response_max_ms": float(resp[:warm].max()),
        "start_lag_ms": percentiles(lag[warm:]),
        "mm2s_send_ms": percentiles(((z["send_done"] - z["start"]) * 1e3)[warm:]) if core is not None else None,
        "s2mm_to_class_ms": percentiles(core[warm:]) if core is not None else None,
        "deadline": d_stats,
        "confidence_zero_miss": zero_miss_upper_bound(acc.size, d_stats["misses"], rho=lag1_autocorr(acc)),
        "reported": {"misses": rep_miss, "max_ms": rep_max, "sched": summ.get("sched"),
                     "class_source": summ.get("class_source"), "aborted": summ.get("aborted"),
                     "involuntary_ctx_switches": summ.get("involuntary_ctx_switches"),
                     "major_faults": summ.get("major_faults")},
        "recomputed_matches_report": (rep_miss is None or rep_miss == d_stats["misses"])
        and (rep_max is None or abs(rep_max - float(acc.max())) < 0.01),
    }


def throughput_loop():
    """2026-10-22 as-fast-as-possible loop: iteration time, NOT deadline (no release schedule)."""
    out = {}
    for mode in ("board_full_baseline", "board_full_pipelined"):
        z = np.load(R / "fpga_realtime_bench_20261022" / mode / "timing.npz")
        it = z["t_iter"] * 1e3
        out[mode] = {"windows": int(it.size), "iteration_ms": percentiles(it),
                     "iterations_over_20.48ms": int((it > PERIOD_MS).sum()),
                     "iterations_over_100ms": int((it > 100).sum()),
                     "throughput_inf_s": float(it.size / (it.sum() / 1e3)),
                     "read_ms": percentiles(z["t_read"] * 1e3), "core_ms": percentiles(z["t_core"] * 1e3)}
    v = json.loads((R / "fpga_realtime_bench_20261022" / "realtime_verdict.json").read_text())
    rep = v["measured_board_only_full_test"]
    out["reported"] = {"pipelined_over_period": rep["pipelined_loop"]["iterations_over_window_period"],
                       "pipelined_throughput": rep["pipelined_loop"]["throughput_inf_s"],
                       "pipelined_max_ms": rep["pipelined_loop"]["max_iteration_ms"]}
    out["matches"] = (out["board_full_pipelined"]["iterations_over_20.48ms"] == out["reported"]["pipelined_over_period"])
    out["note"] = ("Service-time loop paced by the core itself (no fixed release); an iteration over "
                   "20.48 ms is a slow iteration, not a deadline miss. Throughput = windows / sum of "
                   "iteration times (wall time incl. startup gives the reported 60.94).")
    return out


def e2e_runs():
    out = {}
    for run in ("e2e_demo_gui_20261024_231859", "e2e_demo_gui_20261024_233000"):
        v = json.loads((R / run / "e2e_verification.json").read_text())
        rv = subprocess.run([sys.executable, "-m", "tools.verify_e2e_20261024", "new", str(R / run)],
                            cwd=REPO, capture_output=True, text=True)
        out[run] = {"e2e_release_to_render_ms": v["e2e_release_to_render_ms"],
                    "misses_with_clock_bound": v["e2e_misses_with_bound"],
                    "misses_without_bound": v["e2e_misses_without_bound"],
                    "max_clock_err_ms": v["max_clock_err_ms"], "rendered": v["accepted_rendered"],
                    "independent_verifier_rc": rv.returncode,
                    "independent_verifier_tail": rv.stdout.strip().splitlines()[-3:]}
    ex = R / "e2e_existing_ram_mode_20261024"
    out["existing_ram_mode_note"] = "30,000/30,000 late (report); evidence dir " + str(ex.relative_to(REPO))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"boundary_board_ram": BOARD_RAM_BOUNDARY, "period_ms": PERIOD_MS,
           "requirement_windows_per_s": 1000.0 / PERIOD_MS, "board": {}, "s01": {}}
    for tag, rel, ver, dep in BOARD_RUNS:
        r = board_run(rel)
        r.update(version=ver, deployment_evidence=dep, evidence=str(Path("artifacts/results") / rel))
        res["board"][tag] = r
        print(f"{tag:34} acc={r['accepted']:>8} miss={r['deadline']['misses']:>3} "
              f"max={r['response_ms']['max']:.2f} p99.9={r['response_ms'].get('p99.9', float('nan')):.2f} "
              f"match={r['recomputed_matches_report']}", flush=True)
    for c in S01:
        r = board_run(f"artifacts/research/S01_20261113/{c}/out")
        r.update(version="V3 (asserted, S01 runs the vote deployment by name)",
                 evidence=f"artifacts/research/S01_20261113/{c}/out")
        res["s01"][c] = r
        print(f"S01 {c:30} miss={r['deadline']['misses']} max={r['response_ms']['max']:.2f}", flush=True)
    res["throughput_loop_20261022"] = throughput_loop()
    res["e2e_20261024"] = e2e_runs()
    res["all_board_recomputations_match"] = all(r["recomputed_matches_report"] for r in
                                                list(res["board"].values()) + list(res["s01"].values()))
    (out / "audit_existing.json").write_text(json.dumps(res, indent=1))
    print("all recomputations match:", res["all_board_recomputations_match"],
          "| 723 check:", res["throughput_loop_20261022"]["matches"])


if __name__ == "__main__":
    main()
