"""SP04: collect every build's post-route numbers (read from the Vivado/HLS reports, never typed in)
into results.csv / summary.json and draw the figures.

    python hls/research/sp04_dsp/collect_sp04.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts" / "research" / "SP04_DSP_Optimization"
V3 = ROOT / "artifacts" / "results" / "seq256_dma_vote_z7020_20261110"

FIELDS = ["experiment_id", "git_commit", "fpga_device", "optimization_method", "target_dsp_limit", "actual_dsp",
          "lut", "ff", "bram_tiles", "clock_mhz", "hls_latency_cycles_min", "hls_latency_cycles_max", "hls_interval",
          "hls_dsp_estimate", "wns_ns", "tns_ns", "failing_endpoints", "whs_ns", "hold_met", "bitstream_generated",
          "bitstream_sha256", "timing_met", "numerical_verification", "measured_median_ms", "measured_max_ms",
          "throughput_wps", "deadline_misses", "tested_windows", "status", "failure_reason", "evidence"]


def util(p):
    t = Path(p).read_text()
    g = lambda name: re.search(r"^\| %s\s*\|\s*([\d.]+)" % re.escape(name), t, re.M)   # noqa: E731
    return {"lut": int(g("Slice LUTs").group(1)), "ff": int(g("Slice Registers").group(1)),
            "bram_tiles": float(g("Block RAM Tile").group(1)), "actual_dsp": int(g("DSPs").group(1))}


def timing(p):
    t = Path(p).read_text()
    i = t.index("WNS(ns)")
    vals = t[i:].splitlines()[2].split()
    return {"wns_ns": float(vals[0]), "tns_ns": float(vals[1]), "failing_endpoints": int(vals[2]),
            "whs_ns": float(vals[4]), "hold_met": float(vals[4]) >= 0}


def hls(p):
    t = Path(p).read_text()
    m = re.search(r"Latency \(cycles\).*?\n.*?\n.*?\n\s*\|\s*(\d+)\|\s*(\d+)\|.*?\|\s*(\d+)\|", t, re.S)
    d = re.search(r"^\|Total\s*\|\s*\d+\|\s*(\d+)\|", t, re.M)
    return {"hls_latency_cycles_min": int(m.group(1)), "hls_latency_cycles_max": int(m.group(2)),
            "hls_interval": int(m.group(3)), "hls_dsp_estimate": int(d.group(1)) if d else None}


def sha(p):
    p = Path(p)
    if not p.exists():
        return None
    return p.read_text().split()[0]


def row(eid, method, limit, impl_dir, hls_rpt, commit, numer, extra=None):
    r = {k: None for k in FIELDS}
    r.update({"experiment_id": eid, "git_commit": commit, "fpga_device": "xc7z020clg400-1", "optimization_method": method,
              "target_dsp_limit": limit, "clock_mhz": 100, "numerical_verification": numer})
    r.update(util(impl_dir / "post_route_utilization.rpt"))
    r.update(timing(impl_dir / "post_route_timing_summary.rpt"))
    if hls_rpt and Path(hls_rpt).exists():
        r.update(hls(hls_rpt))
    r["timing_met"] = r["wns_ns"] >= 0 and r["failing_endpoints"] == 0 and r["hold_met"]
    shf = next(iter(impl_dir.glob("bitstream_sha256*.txt")), None)
    r["bitstream_sha256"] = sha(shf) if shf else None
    r["bitstream_generated"] = r["bitstream_sha256"] is not None
    r["status"] = "implemented_timing_met" if r["timing_met"] else "implemented_TIMING_FAILED"
    if not r["timing_met"]:
        r["failure_reason"] = "setup timing violated at 100 MHz (WNS %.3f ns, %d endpoints)" % (r["wns_ns"], r["failing_endpoints"])
    r["evidence"] = str(impl_dir.relative_to(ROOT)).replace("\\", "/")
    if extra:
        r.update(extra)
    return r


def main():
    B = OUT / "builds"
    rows = []
    v3 = row("B0_V3_deployed", "baseline (MAX_DSP 210 on IP OOC synthesis)", 210, V3 / "vivado_reports",
             V3 / "hls_reports" / "transformer_top_csynth.rpt", "b31d485",
             "board: 95,404/95,404 logits = C-model, votes = Python (2026-11-11)")
    v3["bitstream_sha256"] = "d721ebf8780e0dc8f929bba74da2d50ca8fb73292a82f8bf90e3bec7f60cfa22"
    v3["bitstream_generated"] = True
    v3["measured_median_ms"], v3["measured_max_ms"] = 15.05, 15.15
    v3["tested_windows"], v3["deadline_misses"], v3["throughput_wps"] = 250000, 0, 48.828
    v3["status"] = "deployed_physically_verified"
    v3["evidence"] += " ; board processing (native loop, DMA start -> result): artifacts/experiments/end_to_end_rt_tail_latency/"
    rows.append(v3)
    c3h = B / "C3_k1_hls" / "transformer_top_csynth.rpt"
    defs = [("C3_k1_maxdsp210", "C3: attention heads 1 key/cycle (architectural), MAX_DSP 210 (not binding)", 210,
             "C3_k1_impl_maxdsp210", "csim 41/41 bit-exact (logits + class, votes = reference); board: not yet"),
            ("C3_k1_maxdsp140", "C3 + MAX_DSP 140", 140, "sweep_c3m140", "same RTL as C3 (csim 41/41); board: not run"),
            ("C3_k1_maxdsp130", "C3 + MAX_DSP 130", 130, "sweep_c3m130", "same RTL as C3 (csim 41/41); board: not run"),
            ("C3_k1_maxdsp120", "C3 + MAX_DSP 120", 120, "sweep_c3m120", "same RTL as C3 (csim 41/41); board: not run"),
            ("C3_k1_maxdsp100", "C3 + MAX_DSP 100", 100, "sweep_c3m100", "same RTL as C3 (csim 41/41); board: not run"),
            ("B2_V3_maxdsp180", "V3 source unchanged, MAX_DSP 180 (constraint only)", 180, "sweep_v3m180",
             "same RTL as V3; board: not run")]
    for eid, meth, lim, d, numer in defs:
        if not (B / d / "post_route_utilization.rpt").exists():
            continue
        h = c3h if eid.startswith("C3") else V3 / "hls_reports" / "transformer_top_csynth.rpt"
        rows.append(row(eid, meth, lim, B / d, h, "see git log of the SP04 branch", numer))
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    figures(rows)
    for r in rows:
        print("%-18s DSP %3d LUT %6d FF %6d WNS %+.3f fail %4d  %s" % (r["experiment_id"], r["actual_dsp"], r["lut"], r["ff"],
              r["wns_ns"], r["failing_endpoints"], r["status"]))


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd = OUT / "figures"
    fd.mkdir(exist_ok=True)
    ok = [r for r in rows if r["timing_met"]]
    bad = [r for r in rows if not r["timing_met"]]
    for fname, ykey, ylabel in (("fig01_dsp_vs_lut.png", "lut", "post-route Slice LUTs"),
                                ("fig02_dsp_vs_wns.png", "wns_ns", "post-route WNS at 100 MHz (ns)"),
                                ("fig03_dsp_vs_latency.png", "hls_latency_cycles_max", "HLS latency (cycles, max)")):
        fig, ax = plt.subplots(figsize=(7, 4.4))
        for grp, mk, col, lab in ((ok, "o", "#1baf7a", "timing met (100 MHz)"), (bad, "x", "#e34948", "timing FAILED")):
            xs = [r["actual_dsp"] for r in grp if r.get(ykey) is not None]
            ys = [r[ykey] for r in grp if r.get(ykey) is not None]
            ax.scatter(xs, ys, marker=mk, s=70, color=col, label=lab)
            for r in grp:
                if r.get(ykey) is not None:
                    ax.annotate(r["experiment_id"].replace("_maxdsp", " cap "), (r["actual_dsp"], r[ykey]), fontsize=7,
                                xytext=(4, 4), textcoords="offset points")
        if ykey == "wns_ns":
            ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xlabel("post-route DSP48E1 (of 220)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.set_title("SP04 design space, xc7z020 (post-route; failed builds marked)")
        fig.tight_layout()
        fig.savefig(fd / fname, dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sel = rows
    import numpy as np
    x = np.arange(len(sel))
    for j, (k, cap, col) in enumerate((("actual_dsp", 220, "#2a78d6"), ("lut", 53200, "#eb6834"),
                                       ("ff", 106400, "#1baf7a"), ("bram_tiles", 140, "#eda100"))):
        ax.bar(x + (j - 1.5) * 0.2, [100 * r[k] / cap for r in sel], 0.2, color=col, label=k)
    ax.set_xticks(x)
    ax.set_xticklabels([r["experiment_id"] for r in sel], rotation=20, fontsize=7, ha="right")
    ax.set_ylabel("% of xc7z020")
    ax.legend(fontsize=8)
    ax.set_title("Resource utilization per build (post-route)")
    fig.tight_layout()
    fig.savefig(fd / "fig04_resources.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
