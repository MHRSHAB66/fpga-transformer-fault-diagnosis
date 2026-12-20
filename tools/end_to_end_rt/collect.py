"""Consolidate the physical SP-E2E-RT runs, re-derive every metric from raw timestamps, and
draw the figures.

    python -m tools.end_to_end_rt.collect --out artifacts/experiments/end_to_end_rt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.end_to_end_rt import analysis as A

REPO = Path(__file__).resolve().parents[2]
PHYS = REPO / "artifacts" / "experiments" / "end_to_end_rt" / "physical"
HIST = REPO / "artifacts" / "results"
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def stage_run(d):
    z = np.load(d / "out" / "rt_stage_raw.npz")
    s = json.loads((d / "out" / "summary.json").read_text())
    m = json.loads((d / "run_meta.json").read_text())
    w = s["warmup"]
    resp = (z["vote_done"] - z["release"]) * 1e3
    stages = {"start_lag": z["start"] - z["release"], "copy": z["copy_done"] - z["start"],
              "mm2s": z["send_done"] - z["copy_done"], "fpga_s2mm": z["done"] - z["send_done"],
              "class_read": z["class_done"] - z["done"], "vote_read": z["vote_done"] - z["class_done"]}
    rep = {"kind": "board_stage", "dir": str(d.relative_to(REPO)), "deployment": m["deployment"],
           "bit_sha256": s["bit_sha256"], "bit_sha256_matches_meta": s["bit_sha256"] == m["bit_sha256_board"],
           "summary": A.summarize(resp[w:], A.PERIOD_MS, aborted=s["aborted"]),
           "cold_start_ms": {"first": float(resp[0]), "warmup_max": float(resp[:w].max())},
           "stages_ms": {k: A.percentiles(v[w:] * 1e3) for k, v in stages.items()},
           "ctx_invol": s["involuntary_ctx_switches"], "major_faults": s["major_faults"],
           "minor_faults": s["minor_faults"], "mlock": s["mlock"], "gc_disabled": s["gc_disabled"],
           "temp_c": s["temp_c"], "has_vote": s["has_vote"], "vote_k": s["vote_k"]}
    return rep, resp[w:], z["release"][w:] - z["release"][w]


def rt_run(d):
    s = json.loads((d / "pc" / "summary.json").read_text())
    m = json.loads((d / "run_meta.json").read_text())
    z = np.load(d / "pc" / "pc_raw.npz")
    srv = json.loads((d / "out" / "summary.json").read_text())
    w = s["warmup"]
    lat = (z["t_rx"] - z["t_rel"]) * 1e3
    rep = {"kind": "roundtrip", "dir": str(d.relative_to(REPO)), "deployment": m["deployment"],
           "bit_sha256": srv["bit_sha256"], "bit_sha256_matches_meta": srv["bit_sha256"] == m["bit_sha256_board"],
           "client_args": m["client_args"], "board_stall": m.get("board_stall"),
           "quickack": srv.get("quickack", False), "pc": s, "server": srv,
           "cold_start_ms": {"first": float(lat[0]), "warmup_max": float(np.nanmax(lat[:w]))}}
    return rep, lat[w:], (z["t_rel"] - z["t_rel"][0])[w:], z


def figures(out, runs, stage_lat, rt_lat, rt_raw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "legend.frameon": False})
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    # tail CCDF of all boundaries (board-stage + round-trip + historical)
    f, ax = plt.subplots(figsize=(9, 4.6))
    series = list(stage_lat.items()) + list(rt_lat.items())
    for i, (name, x) in enumerate(series):
        xs, p = A.ccdf(x[np.isfinite(x)])
        ax.step(xs, p, where="post", color=COL[i % len(COL)], label=name, lw=1.3)
    ax.axvline(A.PERIOD_MS, color="#0b0b0b", lw=0.9, ls="--")
    ax.text(A.PERIOD_MS + 0.3, 0.5, "20.48 ms", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlabel("latency from window release (ms), log scale")
    ax.set_ylabel("P(latency > x)")
    ax.set_title("Tail latency (complementary CDF), physical runs on the Z-Turn", loc="left")
    ax.legend(fontsize=6.5, loc="lower left")
    f.tight_layout()
    f.savefig(fig / "fig01_tail_ccdf.png")
    plt.close(f)
    # histograms
    f, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    for i, (name, x) in enumerate(stage_lat.items()):
        axs[0].hist(x, bins=200, histtype="step", color=COL[i], label=name, log=True)
    for i, (name, x) in enumerate(rt_lat.items()):
        axs[1].hist(x[np.isfinite(x)], bins=200, histtype="step", color=COL[(i + 3) % len(COL)],
                    label=name, log=True)
    for a, t in zip(axs, ("B: board boundary (board clock)", "C/D: PC → board → PC (PC clock)")):
        a.axvline(A.PERIOD_MS, color="#0b0b0b", lw=0.9, ls="--")
        a.set_title(t, loc="left")
        a.set_xlabel("ms")
        a.legend(fontsize=6.5)
    f.tight_layout()
    f.savefig(fig / "fig02_histograms.png")
    plt.close(f)
    # timelines
    n = len(rt_raw) + 1
    f, axs = plt.subplots(n, 1, figsize=(11, 2.0 * n), sharex=False)
    axs = np.atleast_1d(axs)
    (name0, x0), = list(stage_lat.items())[:1] or [("", np.array([]))]
    t0 = runs["_stage_time"].get(name0)
    if t0 is not None:
        axs[0].plot(t0 / 60, x0, ",", color=COL[0])
        axs[0].set_title(name0 + " — per-window response vs time", loc="left")
        axs[0].set_xlabel("minutes")
    for i, (name, (t, lat, occ)) in enumerate(rt_raw.items(), start=1):
        axs[i].plot(t, lat, ",", color=COL[i % len(COL)])
        a2 = axs[i].twinx()
        a2.plot(t, occ, color="#8a8984", lw=0.6)
        a2.set_ylabel("PC queue", fontsize=7)
        axs[i].set_title(name + " — latency (dots) and PC-side queue occupancy (line)", loc="left")
        axs[i].set_xlabel("seconds")
    for a in axs:
        a.axhline(A.PERIOD_MS, color="#0b0b0b", lw=0.8, ls="--")
        a.set_ylabel("ms")
    f.tight_layout()
    f.savefig(fig / "fig03_timelines.png")
    plt.close(f)
    # stage breakdown of the main round-trip run
    main = runs.get("_main_rt")
    if main:
        st = main["pc"]["stages_ms"]
        order = ["release_lateness_pc", "pc_send_call", "board_frame_receive", "board_queue_wait",
                 "board_copy_mm2s", "board_fpga_s2mm", "board_class_vote_read", "network_and_stacks"]
        f, ax = plt.subplots(figsize=(9, 3.4))
        med = [st[k]["median"] for k in order]
        p99 = [st[k].get("p99.9", st[k]["max"]) for k in order]
        ax.barh(order, med, color=COL[0], label="median")
        ax.scatter(p99, order, color=COL[1], zorder=3, label="p99.9", s=14)
        ax.set_xlabel("ms (each stage on one clock)")
        ax.set_title("C/D stage breakdown, periodic PC → board → PC run", loc="left")
        ax.legend(fontsize=7)
        f.tight_layout()
        f.savefig(fig / "fig04_stage_breakdown.png")
        plt.close(f)
    # release jitter (PC) vs board start lag
    f, ax = plt.subplots(figsize=(8, 3.4))
    for i, (name, x) in enumerate(runs["_jitter"].items()):
        xs, p = A.ccdf(np.abs(x[np.isfinite(x)]) + 1e-6)
        ax.step(xs, p, where="post", color=COL[i], label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("release error (ms)")
    ax.set_ylabel("P(error > x)")
    ax.set_title("Release jitter: board timed loop vs PC sender", loc="left")
    ax.legend(fontsize=7)
    f.tight_layout()
    f.savefig(fig / "fig05_release_jitter.png")
    plt.close(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    runs, table = {"_stage_time": {}, "_jitter": {}}, []
    stage_lat, rt_lat, rt_raw = {}, {}, {}
    for d in sorted(PHYS.iterdir()):
        if not (d / "run_meta.json").exists():
            continue
        tag = d.name.split("_", 2)[-1]
        if (d / "out" / "rt_stage_raw.npz").exists():
            rep, lat, t = stage_run(d)
            name = "B %s (%s)" % (tag, Path(rep["deployment"]).name.split("_z7020")[0])
            stage_lat[name] = lat
            runs["_stage_time"][name] = t
            z = np.load(d / "out" / "rt_stage_raw.npz")
            runs["_jitter"]["board start lag " + tag] = (z["start"] - z["release"]) * 1e3
        elif (d / "pc" / "summary.json").exists():
            rep, lat, t, z = rt_run(d)
            name = "C/D %s" % tag
            if not tag.startswith("smoke"):
                rt_lat[name] = lat
                occ = A.queue_occupancy(z["t_rel"], z["t_rx"])[rep["pc"]["warmup"]:]
                rt_raw[name] = (t, lat, occ)
                runs["_jitter"]["PC release " + tag] = (z["t_send_start"] - z["t_rel"]) * 1e3
            if tag.startswith("rt_periodic30k"):
                runs["_main_rt"] = rep
        else:
            continue
        table.append({"tag": tag, **rep})
    hist = HIST / "raw_core_board_rt_20261111_173322" / "out" / "rt_raw.npz"
    if hist.exists():
        z = np.load(hist)
        stage_lat["B historical 1.4M (asserted V3, class read)"] = ((z["done"] - z["release"]) * 1e3)[200:]
    (out / "physical_summary.json").write_text(json.dumps(table, indent=1, default=float))
    figures(out, runs, stage_lat, rt_lat, rt_raw)
    for r in table:
        if r["kind"] == "board_stage":
            s = r["summary"]
            print("%-22s B  n=%d miss=%d max=%.2f p99.9=%s bit_ok=%s" % (
                r["tag"], s["latency_ms"]["n"], s["deadline"]["misses"], s["latency_ms"]["max"],
                A.fmt(s["latency_ms"].get("p99.9")), r["bit_sha256_matches_meta"]))
        else:
            s = r["pc"]["D_ready_to_result"]
            print("%-22s CD n=%d miss=%d med=%.2f p99.9=%s max=%.2f thr=%s seq=%s ok=%s" % (
                r["tag"], s["latency_ms"]["n"], s["deadline"]["misses"], s["latency_ms"]["median"],
                A.fmt(s["latency_ms"].get("p99.9")), s["latency_ms"]["max"],
                A.fmt(r["pc"]["throughput_results_per_s"]), r["pc"]["sequence"]["missing"],
                r["pc"]["outputs_ok"]))


if __name__ == "__main__":
    main()
