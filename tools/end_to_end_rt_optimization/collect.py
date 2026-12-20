"""Consolidate the optimization runs (re-derived from raw logs) into a table and figures.

    python -m tools.end_to_end_rt_optimization.collect
Writes artifacts/experiments/end_to_end_rt_optimization/{summary.json, comparison.md, figures/}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.end_to_end_rt import analysis as A
from tools.end_to_end_rt import run_board as RB

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts" / "experiments" / "end_to_end_rt_optimization"
PHYS = BASE / "physical"
OLD = REPO / "artifacts" / "experiments" / "end_to_end_rt" / "physical" / "20261220_131432_rt_periodic30k"
KEY_RUNS = ("s1_baseline_orig", "s1_baseline_gilfix", "s2_A_full_i32", "s2_D_full_i32_bp50_nudge300",
            "s3_full_window_10k", "s3_cand_c64_30k", "s4_final_c64_100k")
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#555555"]


def old_baseline():
    """Audit run (original server + original Python client): reported, lower bound and upper bound."""
    z = np.load(OLD / "pc" / "pc_raw.npz")
    w = 200
    lat = (z["t_rx"] - z["t_rel"])[w:] * 1e3
    lb = ((z["t_send_start"] - z["t_rel"]) + (z["b_tx"] - z["b_hdr"]))[w:] * 1e3
    return lat, lb


def runs():
    out = []
    for d in sorted(PHYS.glob("*")):
        if (d / "analysis.json").exists():
            out.append(("opt", d, json.loads((d / "analysis.json").read_text())))
        elif (d / "run_meta.json").exists() and (d / "pc" / "summary.json").exists():
            out.append(("baseline", d, json.loads((d / "pc" / "summary.json").read_text())))
    return out


def lat_of(kind, d, rep):
    if kind == "opt":
        from tools.end_to_end_rt_optimization.analyze import load_run
        meta, n, P, B, order, got = load_run(d)
        return (P["rx"] - P["R"])[rep["warmup"]:] * 1e3
    z = np.load(d / "pc" / "pc_raw.npz")
    return (z["t_rx"] - z["t_rel"])[rep["warmup"]:] * 1e3


def row(kind, d, rep):
    meta = json.loads((d / "run_meta.json").read_text())
    if kind == "opt":
        s = rep["D_window_ready_to_result"]
        cfg = "chunk=%s fmt=%s prio=%s spin=%s nudge=%s | %s" % (
            rep["meta"]["chunk_samples"], rep["meta"]["fmt"], rep["meta"]["prio"], rep["meta"]["spin_us"],
            rep["meta"]["nudge_us"], " ".join(meta["board_command"].split()[9:]) or "no server options")
        outs = rep["outputs"]["all_equal"]
        thr = rep["throughput_results_per_s"]
        stages = {k: v.get("median") for k, v in rep["stages_ms"].items()}
        net = meta.get("net")
    else:
        s = rep["D_ready_to_result"]
        cfg = "original server + original Python client" + (" + GIL fix" if meta.get("gil_fix_switchinterval_s") else "")
        outs = rep["outputs_ok"]
        thr = rep["throughput_results_per_s"]
        stages, net = {}, None
    L = s["latency_ms"]
    return {"run": d.name, "kind": kind, "config": cfg, "n": L["n"], "received": rep["received"],
            "median": L["median"], "p99": L.get("p99"), "p99.9": L.get("p99.9"), "p99.99": L.get("p99.99"),
            "max": L["max"], "misses": s["deadline"]["misses"], "miss_ratio": s["deadline"]["miss_ratio"],
            "max_consecutive": s["deadline"]["max_consecutive_misses"], "max_lateness": s["deadline"]["max_lateness_ms"],
            "class": s["deadline"]["class"], "outputs_bit_exact": bool(outs), "throughput": thr,
            "stage_medians_ms": stages, "net": net, "temp_c": (rep.get("server") or {}).get("temp_c")}


def figures(series, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = BASE / "figures"
    fd.mkdir(exist_ok=True)
    # CCDF
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, (name, lat) in enumerate(series):
        x = np.sort(lat[np.isfinite(lat)])
        y = 1.0 - np.arange(len(x)) / len(x)
        ax.semilogy(x, y, color=COL[i % len(COL)], lw=1.4, label=name)
    ax.axvline(A.PERIOD_MS, color="k", ls="--", lw=1)
    ax.text(A.PERIOD_MS + 0.2, 0.5, "deadline 20.48 ms", rotation=90, va="center")
    ax.set_xlabel("window ready -> result at PC (ms)")
    ax.set_ylabel("P(latency > x)")
    ax.set_xlim(14, 45)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("PC -> board -> PC, V3 (MEASURED-PHYSICAL)")
    fig.tight_layout()
    fig.savefig(fd / "fig01_ccdf_before_after.png", dpi=150)
    plt.close(fig)
    # histogram
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (name, lat) in enumerate(series):
        ax.hist(lat[np.isfinite(lat)], bins=np.arange(14, 40, 0.1), histtype="step", color=COL[i % len(COL)],
                label=name, density=True)
    ax.axvline(A.PERIOD_MS, color="k", ls="--", lw=1)
    ax.set_xlabel("latency (ms)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fd / "fig02_histograms.png", dpi=150)
    plt.close(fig)
    # timelines
    n = len(series)
    fig, axs = plt.subplots(n, 1, figsize=(9, 1.9 * n), sharex=False, squeeze=False)
    for i, (name, lat) in enumerate(series):
        a = axs[i][0]
        a.plot(np.arange(len(lat)), lat, ",", color=COL[i % len(COL)])
        a.axhline(A.PERIOD_MS, color="k", ls="--", lw=0.8)
        a.set_ylim(14, 45)
        a.set_title(name, fontsize=8)
        a.set_ylabel("ms", fontsize=8)
    axs[-1][0].set_xlabel("window")
    fig.tight_layout()
    fig.savefig(fd / "fig03_timelines.png", dpi=130)
    plt.close(fig)
    # stage breakdown of opt runs
    opt = [r for r in rows if r["kind"] == "opt" and r["stage_medians_ms"]]
    if opt:
        keys = ["pc_release_lateness_last_chunk", "board_last_chunk_receive", "board_window_wait", "board_mm2s",
                "board_fpga_s2mm", "board_class_vote_read", "network_and_stacks"]
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(opt) + 2))
        for i, r in enumerate(opt):
            left = 0.0
            for j, k in enumerate(keys):
                v = max(0.0, r["stage_medians_ms"].get(k) or 0.0)
                ax.barh(i, v, left=left, color=COL[j % len(COL)], label=k if i == 0 else None)
                left += v
        ax.set_yticks(range(len(opt)))
        ax.set_yticklabels([r["run"][16:] for r in opt], fontsize=7)
        ax.axvline(A.PERIOD_MS, color="k", ls="--", lw=1)
        ax.set_xlabel("median stage time (ms), window ready -> result")
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(fd / "fig04_stage_breakdown.png", dpi=150)
        plt.close(fig)
    # before/after bars
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = [nm for nm, _ in series]
    for j, q in enumerate([50, 99, 99.9]):
        vals = [np.percentile(l[np.isfinite(l)], q) for _, l in series]
        ax.bar(np.arange(len(vals)) + (j - 1) * 0.27, vals, width=0.27, label="p%s" % q, color=COL[j])
    ax.axhline(A.PERIOD_MS, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([nm[:28] for nm in names], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("ms")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fd / "fig05_before_after.png", dpi=150)
    plt.close(fig)


def main():
    lat_old, lb_old = old_baseline()
    series = [("audit 2026-12-20 as reported (GIL-inflated)", lat_old),
              ("audit 2026-12-20 lower bound", lb_old)]
    rows = []
    for kind, d, rep in runs():
        r = row(kind, d, rep)
        rows.append(r)
        if any(d.name.endswith(k) for k in KEY_RUNS):
            series.append((d.name[16:], lat_of(kind, d, rep)))
    (BASE / "summary.json").write_text(json.dumps(rows, indent=1, default=float))
    lines = ["| run | config | n | median | p99 | p99.9 | max | misses | bit-exact | throughput |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v: "-" if v is None else "%.2f" % v      # noqa: E731
        lines.append("| %s | %s | %d | %s | %s | %s | %s | %d (%.4f%%) | %s | %.3f |" % (
            r["run"], r["config"], r["n"], f(r["median"]), f(r["p99"]), f(r["p99.9"]), f(r["max"]),
            r["misses"], 100 * r["miss_ratio"], r["outputs_bit_exact"], r["throughput"]))
    (BASE / "comparison.md").write_text("\n".join(lines) + "\n")
    figures(series, rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
