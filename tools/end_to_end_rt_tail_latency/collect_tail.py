"""Consolidate Phase-2 runs (re-derived from raw logs) into a comparison table, figures and a manifest.

    python -m tools.end_to_end_rt_tail_latency.collect_tail
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.end_to_end_rt import analysis as A
from tools.end_to_end_rt.manifest import files_under, sha
from tools.end_to_end_rt_optimization.analyze import load_run

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "artifacts" / "experiments" / "end_to_end_rt_tail_latency"
PHYS = BASE / "physical"
P1_FINAL = REPO / "artifacts" / "experiments" / "end_to_end_rt_optimization" / "physical" / "20261220_185358_s4_final_c64_100k"
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#555555"]


def runs():
    for d in sorted(PHYS.glob("*")):
        if (d / "analysis_tail.json").exists():
            yield d, json.loads((d / "analysis_tail.json").read_text()), json.loads((d / "run_meta.json").read_text())


def series(d, warm=200):
    meta, n, P, B, order, got = load_run(d)
    D = (P["rx"] - P["R"]) * 1e3
    u = d / "client_udp.bin"
    Df = D
    if u.exists():
        Du = (np.fromfile(u) - P["R"]) * 1e3
        Df = np.fmin(D, Du)
    return D[warm:], Df[warm:], (P["R"] - P["R"][0])[warm:]


def main():
    rows = []
    for d, r, m in runs():
        h = r["headline"]
        L = h["D_latency_ms"]
        F = r.get("udp", {}).get("D_first_available") if r.get("udp") else None
        opts = " ".join(m["board_command"].split()[9:])
        rows.append({"run": d.name, "server": m.get("server"), "deployment": Path(m["deployment"]).name,
                     "chunk": int(r["phase1_analysis"]["meta"]["chunk_samples"]), "udp_flows": m.get("udp_flows", 1) if m.get("udp_port") else 0,
                     "gui": m.get("gui"), "pc_load": m.get("pc_load"), "opts": opts, "n": L["n"],
                     "tcp_median": L["median"], "tcp_p999": L.get("p99.9"), "tcp_max": L["max"],
                     "tcp_misses": h["D_deadline"]["misses"],
                     "first_median": F["latency_ms"]["median"] if F else None,
                     "first_p99": F["latency_ms"]["p99"] if F else None,
                     "first_p999": F["latency_ms"].get("p99.9") if F else None,
                     "first_max": F["latency_ms"]["max"] if F else None,
                     "first_misses": F["deadline"]["misses"] if F else None,
                     "bit_exact": h["outputs"]["all_equal"], "received": h["received"],
                     "missing": h["sequence"]["missing"], "udp_missing": (h["udp"] or {}).get("missing"),
                     "causes": h["miss_causes"],
                     "board_proc_p999": r["phase1_analysis"]["stages_ms"]["board_last_rx_to_tx"].get("p99.9"),
                     "throughput": r["phase1_analysis"]["throughput_results_per_s"], "temp_c": h["temp_c"]})
    (BASE / "summary.json").write_text(json.dumps(rows, indent=1, default=float))
    f = lambda v: "-" if v is None else ("%.2f" % v if isinstance(v, float) else str(v))     # noqa: E731
    lines = ["| run | server | bitstream | chunk | UDP flows | n | TCP median | TCP p99.9 | TCP max | TCP misses | first-available median | p99 | p99.9 | max | first-available misses | bit-exact |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append("| %s | %s | %s | %d | %s | %d | %s | %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
            x["run"][16:], x["server"], "V4" if "noiseaug" in x["deployment"] else "V3", x["chunk"], x["udp_flows"],
            x["n"], f(x["tcp_median"]), f(x["tcp_p999"]), f(x["tcp_max"]), x["tcp_misses"], f(x["first_median"]),
            f(x["first_p99"]), f(x["first_p999"]), f(x["first_max"]), f(x["first_misses"]), x["bit_exact"]))
    (BASE / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figures()
    manifest()


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = BASE / "figures"
    fd.mkdir(exist_ok=True)
    final = sorted(PHYS.glob("*_s4_final_native_c64_udp2_100k"))[-1]
    D4, F4, t4 = series(final)
    D1, _, _ = series(P1_FINAL)
    s3a = sorted(PHYS.glob("*_s3a_cand_native_c64_udp2_30k"))[-1]
    D3, F3, _ = series(s3a)
    sets = [("Phase 1 final (Python board, TCP), 100k", D1), ("Phase 2 final, TCP only, 100k", D4),
            ("Phase 2 final, first of TCP+2xUDP, 100k", F4), ("Phase 2 S3a, first of TCP+2xUDP, 30k", F3)]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, (nm, x) in enumerate(sets):
        x = np.sort(x[np.isfinite(x)])
        ax.semilogy(x, 1 - np.arange(len(x)) / len(x), color=COL[i], lw=1.5, label=nm)
    ax.axvline(A.PERIOD_MS, color="k", ls="--", lw=1)
    ax.text(A.PERIOD_MS + 0.2, 0.3, "deadline 20.48 ms", rotation=90)
    ax.set_xlim(14, 50)
    ax.set_xlabel("window ready -> result available at the PC application (ms)")
    ax.set_ylabel("P(latency > x)")
    ax.set_title("Tail latency, V3, MEASURED-PHYSICAL")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(fd / "fig01_ccdf_phase1_vs_phase2.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(t4, D4, ",", color=COL[1], label="TCP")
    ax.plot(t4, F4, ",", color=COL[2], label="first available")
    ax.axhline(A.PERIOD_MS, color="k", ls="--", lw=0.8)
    ax.set_ylim(14, 50)
    ax.set_xlabel("time since start (s)")
    ax.set_ylabel("ms")
    ax.set_title("Phase 2 final 100k: deadline timeline (episodes at ~83 s and ~1,680 s)")
    ax.legend(markerscale=20, fontsize=8)
    fig.tight_layout()
    fig.savefig(fd / "fig02_final_timeline.png", dpi=140)
    plt.close(fig)
    r = json.loads((final / "analysis_tail.json").read_text())
    c1 = json.loads((REPO / "artifacts" / "experiments" / "end_to_end_rt_tail_latency" / "forensics" /
                     "phase1_final_100k_forensics.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = ["board processing", "result path (before PC TCP)", "result path (unresolved)", "PC->board", "PC release"]
    p1 = [6, 41, 0, 0, 0]
    c = r["miss_attribution"]["counts"]
    p2 = [c.get("board_processing_stall", 0), c.get("result_before_pc_tcp", 0), c.get("result_path_unresolved", 0),
          c.get("uplink_pc_to_board", 0), c.get("pc_release", 0)]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, p1, 0.4, color=COL[0], label="Phase 1 final (TCP, 47 misses)")
    ax.bar(x + 0.2, p2, 0.4, color=COL[1], label="Phase 2 final, TCP path (%d misses)" % sum(p2))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, fontsize=8)
    ax.set_ylabel("misses per 100k")
    ax.legend(fontsize=8)
    ax.set_title("Failure causes (attribution in analyze_tail.py)")
    fig.tight_layout()
    fig.savefig(fd / "fig03_failure_causes.png", dpi=150)
    plt.close(fig)
    z = np.load(final / "out" / "server_raw.npz")
    z1 = np.load(P1_FINAL / "out" / "server_raw.npz")
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (nm, zz) in enumerate((("Phase 1 Python board loop", z1), ("Phase 2 native board loop", z))):
        b = np.sort((zz["t_tx"] - zz["t_last_rx"])[200:] * 1e3)
        ax.semilogy(b, 1 - np.arange(len(b)) / len(b), color=COL[i], label=nm)
    ax.set_xlabel("board: last chunk received -> result sent (ms, board clock)")
    ax.set_ylabel("P(> x)")
    ax.set_xlim(14.5, 24)
    ax.legend(fontsize=8)
    ax.set_title("Board processing tail, 100k windows each (MEASURED-PHYSICAL)")
    fig.tight_layout()
    fig.savefig(fd / "fig04_board_processing_tail.png", dpi=150)
    plt.close(fig)


def manifest():
    out = BASE / "evidence_manifest.json"
    res = {"new": {}, "original": {}}
    for group, roots in (("new", ["artifacts/experiments/end_to_end_rt_tail_latency", "tools/end_to_end_rt_tail_latency",
                                  "tests/end_to_end_rt_tail_latency"]),
                         ("original", ["artifacts/experiments/end_to_end_rt_optimization/physical/20261220_185358_s4_final_c64_100k",
                                       "pynq/fault_classifier.py", "host/temporal_vote.py",
                                       "artifacts/results/onchip_preprocess_20261109/csim_raw_argmax/csim_logits.txt",
                                       "artifacts/results/noiseaug_int10_20261111/csim_raw_argmax/csim_logits.txt"])):
        for root in roots:
            for p in files_under(root):
                if p.resolve() == out.resolve() or p.suffix == ".exe" or "__pycache__" in p.parts:
                    continue
                res[group][str(p.relative_to(REPO)).replace("\\", "/")] = {"sha256": sha(p), "bytes": p.stat().st_size}
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
