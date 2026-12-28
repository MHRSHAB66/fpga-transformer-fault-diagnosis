"""Generate the data figures of the DEAI BSc-thesis extended technical summary.

Every plotted value is read from a repository artifact (paths below). The few
values that exist only as tables in reports (HLS C-synthesis estimates of the
SEQ=1024 optimisation campaign) are copied verbatim with their source.
Key numbers are re-checked against the values quoted in the summary; the
script aborts if any check fails.

Run from the repository root:
    python docs/applications/deai_thesis_summary/scripts/make_figures.py
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
RES = ROOT / "artifacts" / "results"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8.5,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
C_MAIN, C_ALT, C_GREY, C_RED = "#1f4e79", "#c55a11", "#7f7f7f", "#b00020"
CLASSES = ["Normal", "Imbalance", "Misalign.", "Bearing"]


def check(name: str, got: float, want: float, tol: float) -> None:
    if abs(got - want) > tol:
        raise SystemExit(f"CHECK FAILED {name}: got {got}, expected {want}")
    print(f"[ok] {name}: {got:.6g}")


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 3 -- HLS interval estimates along the design history (log scale)
# Sources: docs/reports/hls_realtime_continuation.md (SEQ=1024 rows),
# artifacts/results/seq256_dma_system_dsp_margin_dma16_z7020_20261008/summary.json
# (V1, 1,490,527 cycles) and
# artifacts/results/seq256_dma_vote_z7020_20261110/hls_reports/transformer_top_csynth.rpt
# (V3, max latency 1,504,183 cycles). All are Vitis HLS 2020.2 C-synthesis
# estimates for xc7z020 at 10 ns, not board measurements.
# ---------------------------------------------------------------------------
def fig_hls() -> None:
    rows = [
        ("SEQ=1024\nstarting point", 32_863_881),
        ("+ query-level\nDATAFLOW,\nK/V reduce x2", 25_762_760),
        ("+ explicit\nper-head\nprocesses", 9_835_467),
        ("+ attention\nx2, FFN x4", 7_212_718),
        ("+ fused K+V\nprojection", 6_229_677),
        ("SEQ=256\n(4:1 aggr.)\nV1 core", 1_490_527),
        ("SEQ=256\nV3 core\n(raw + vote)", 1_504_183),
    ]
    rpt = (RES / "seq256_dma_vote_z7020_20261110/hls_reports/transformer_top_csynth.rpt").read_text()
    assert "1504183" in rpt, "V3 csynth latency not found"
    ms = [c / 1e5 for _, c in rows]  # cycles at 100 MHz -> ms
    fig, ax = plt.subplots(figsize=(6.3, 2.0))
    colors = [C_GREY] * 5 + [C_MAIN] * 2
    x = np.arange(len(rows))
    ax.bar(x, ms, color=colors, width=0.62)
    for xi, m in zip(x, ms):
        ax.text(xi, m * 1.12, f"{m:.1f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(20.48, color=C_RED, lw=1, ls="--", label="window period 20.48 ms")
    ax.legend(frameon=False, loc="upper right")
    ax.set_yscale("log")
    ax.set_ylim(8, 700)
    ax.set_ylabel("HLS interval estimate (ms)")
    ax.set_xticks(x, [r for r, _ in rows], fontsize=6.6)
    save(fig, "fig3_hls_progression")


# ---------------------------------------------------------------------------
# Fig. 4 -- board-boundary response-time distributions (measured)
# ---------------------------------------------------------------------------
def fig_latency() -> None:
    v3 = np.load(ROOT / "artifacts/experiments/end_to_end_rt/physical/"
                 "20261220_122700_v3_stage100k/out/rt_stage_raw.npz")
    r_v3 = (v3["vote_done"] - v3["release"])[200:] * 1e3  # 200 warm-up windows
    check("V3 100k accepted windows", len(r_v3), 100_000, 0)
    check("V3 100k max response (ms)", r_v3.max(), 16.941, 0.002)
    stage = (v3["done"] - v3["send_done"])[200:] * 1e3

    en = np.load(RES / "raw_core_board_rt_20261111_173322/out/rt_raw.npz")
    r_en = (en["done"] - en["release"])[200:] * 1e3
    check("endurance accepted windows", len(r_en), 1_400_000, 0)
    check("endurance max response (ms)", r_en.max(), 19.25, 0.006)
    check("endurance misses", int((r_en > 20.48).sum()), 0, 0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.15),
                               gridspec_kw={"width_ratios": [1.35, 1]})
    for r, lab, col in [(r_en, "1.4 M windows, historical\n(class read; no identity record)", C_GREY),
                        (r_v3, "100 k windows, V3\n(vote read; hash recorded)", C_MAIN)]:
        s = np.sort(r)
        ccdf = 1.0 - np.arange(len(s)) / len(s)
        a.step(s, ccdf, where="post", color=col, lw=1.1, label=lab)
    a.axvline(20.48, color=C_RED, ls="--", lw=1)
    a.text(20.35, 1.5e-5, "deadline\n20.48 ms", color=C_RED, ha="right", fontsize=7)
    a.set_yscale("log")
    a.set_xlim(15.6, 21)
    a.set_ylim(5e-7, 1.5)
    a.set_xlabel("response time (ms)")
    a.set_ylabel("P(response > t)")
    a.legend(loc="center left", frameon=False, fontsize=6.2, bbox_to_anchor=(0.29, 0.68))
    a.set_title("(a) board boundary, RAM-resident windows", loc="left")

    names = ["copy", "MM2S", "FPGA +\nS2MM", "class\nread", "vote\nread"]
    seg = [v3["copy_done"] - v3["start"], v3["send_done"] - v3["copy_done"],
           v3["done"] - v3["send_done"], v3["class_done"] - v3["done"],
           v3["vote_done"] - v3["class_done"]]
    med = [np.median(s[200:]) * 1e3 for s in seg]
    mx = [np.max(s[200:]) * 1e3 for s in seg]
    check("V3 FPGA+S2MM median (ms)", med[2], 14.961, 0.002)
    yy = np.arange(len(names))[::-1]
    b.barh(yy, med, color=C_MAIN, height=0.55, label="median")
    b.scatter(mx, yy, color=C_ALT, marker="|", s=90, zorder=3, label="max")
    for yi, m, x in zip(yy, med, mx):
        b.text(max(m, x) + 0.25, yi, f"{m:.2f} / {x:.2f}", va="center", fontsize=6.6)
    b.set_yticks(yy, names)
    b.set_xlim(0, 19)
    b.set_xlabel("stage time (ms), median / max")
    b.legend(loc="lower right", frameon=False)
    b.set_title("(b) V3 stages (100 k windows)", loc="left")
    print(f"[info] stage spread FPGA+S2MM: {stage.min():.3f}..{stage.max():.3f} ms")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_board_latency")


# ---------------------------------------------------------------------------
# Fig. 5 -- confusion matrix of the physical board (V3 per-window class)
#           and temporal vote (causal majority, per recording)
# ---------------------------------------------------------------------------
def fig_confusion_vote() -> None:
    pred = np.loadtxt(RES / "raw_core_board_fulltest_20261111_130927/pred.txt", dtype=int)
    y = np.loadtxt(RES / "fpga_rawinput_testset_20261109/labels.txt", dtype=int)
    check("board correct windows", int((pred == y).sum()), 93_277, 0)
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (y, pred), 1)
    rec = cm / cm.sum(1, keepdims=True)

    tv = json.loads((RES / "paper_analysis_20261110/temporal_vote.json").read_text())
    ks = [1, 3, 5, 9, 15, 25]
    acc = [tv[f"k={k}"]["accuracy"] for k in ks]
    nrec = [tv[f"k={k}"]["recall_per_class"][0] for k in ks]
    mf1 = [tv[f"k={k}"]["macro_f1"] for k in ks]
    check("vote k=5 per-recording accuracy", acc[2], 99.556, 1e-9)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.3),
                               gridspec_kw={"width_ratios": [1.1, 1.2]})
    a.imshow(rec, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{cm[i, j]:,}\n{100 * rec[i, j]:.1f}%", ha="center",
                   va="center", fontsize=5.4,
                   color="white" if rec[i, j] > 0.6 else "black")
    a.set_xticks(range(4), CLASSES, fontsize=6.4, rotation=25, ha="right")
    a.set_yticks(range(4), CLASSES, fontsize=6.4)
    a.set_xlabel("predicted (FPGA class register)")
    a.set_ylabel("true class")
    a.set_title("(a) confusion matrix, 95,404 windows", loc="left")
    for s in a.spines.values():
        s.set_visible(False)

    x = np.arange(len(ks))
    b.plot(x, acc, "o-", color=C_MAIN, ms=3.5, lw=1.2, label="accuracy")
    b.plot(x, mf1, "s-", color=C_GREY, ms=3.2, lw=1.0, label="macro-F1")
    b.plot(x, nrec, "^-", color=C_ALT, ms=3.5, lw=1.2, label="Normal recall")
    b.set_xticks(x, [f"{k}\n{k * 20.48:.0f} ms" for k in ks])
    b.set_xlabel("vote length $k$ (windows / time span)")
    b.set_ylabel("%")
    b.set_ylim(85, 100.8)
    b.legend(frameon=False, loc="lower right")
    b.set_title("(b) majority vote over $k$ windows", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig5_confusion_vote")


# ---------------------------------------------------------------------------
# Fig. 6 -- additive white-noise robustness, INT10 C-model (= board, bit-exact)
# ---------------------------------------------------------------------------
def fig_noise() -> None:
    dep = json.loads((RES / "robustness_20261110/summary.json").read_text())
    aug = json.loads((RES / "robustness_noiseaug_int10_20261111/summary.json").read_text())
    keys = ["clean", "snr30", "snr20", "snr10", "snr5", "snr0", "snr-5"]
    labels = ["clean", "30", "20", "10", "5", "0", "$-5$"]
    check("deployed 0 dB accuracy", dep["snr0"]["accuracy"], 0.827827, 1e-6)
    check("noise-aug 0 dB accuracy", aug["snr0"]["accuracy"], 0.901304, 1e-6)
    x = np.arange(len(keys))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 1.85), sharex=True)
    for d, lab, col, mk in [(dep, "deployed weights (V2/V3)", C_MAIN, "o"),
                            (aug, "noise-augmented weights (V4)", C_ALT, "s")]:
        a.plot(x, [100 * d[k]["accuracy"] for k in keys], marker=mk, color=col,
               ms=3.2, lw=1.2, label=lab)
        b.plot(x, [100 * d[k]["recall_per_class"][0] for k in keys], marker=mk,
               color=col, ms=3.2, lw=1.2, label=lab)
    a.set_ylabel("accuracy (%)")
    b.set_ylabel("Normal-class recall (%)")
    for ax, t in [(a, "(a) per-window accuracy"), (b, "(b) Normal recall")]:
        ax.set_xticks(x, labels)
        ax.set_xlabel("SNR (dB)")
        ax.set_title(t, loc="left")
    a.legend(frameon=False, loc="lower left", fontsize=6.8)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig6_noise")


# ---------------------------------------------------------------------------
# Fig. 7 -- SP03 model comparison (validation only; branch
#           research/sp03-model-comparison, artifacts/research/SP03_20261218/analysis)
# ---------------------------------------------------------------------------
def _sp03_csv(name: str) -> list[dict]:
    txt = subprocess.run(
        ["git", "show", f"research/sp03-model-comparison:artifacts/research/"
                        f"SP03_20261218/analysis/{name}.csv"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return list(csv.DictReader(io.StringIO(txt)))


def fig_sp03() -> None:
    e1 = {r["model"]: r for r in _sp03_csv("E1_clean")}
    e2 = {(r["model"], r["condition"]): r for r in _sp03_csv("E2_noise")}
    e5 = {(r["model"], r["fraction"]): r for r in _sp03_csv("E5_data_efficiency")}
    models = [("T1", "Transformer T1\n(deployed arch.)"), ("N1", "1D CNN N1"),
              ("LR-spec_amp", "spectral LR"), ("HGB-spec_amp", "spectral GBDT")]
    clean = [100 * float(e1[m]["bal_mean_seeds"]) for m, _ in models]
    noise0 = [100 * float(e2[(m + "+noise", "0")]["balanced_accuracy"]) for m, _ in models]
    d5 = [100 * float(e5[(m, "0.05")]["balanced_mean"]) for m, _ in models]
    check("SP03 T1 clean balanced acc", clean[0], 98.150, 0.001)
    check("SP03 T1+noise 0 dB", noise0[0], 85.419, 0.001)
    check("SP03 N1+noise 0 dB", noise0[1], 96.440, 0.001)
    groups = ["clean data\n(3 seeds)", "0 dB, matched\nnoise-aug. training", "5 % of training\nfiles"]
    vals = np.array([clean, noise0, d5])
    fig, ax = plt.subplots(figsize=(6.3, 1.95))
    w = 0.19
    cols = [C_MAIN, "#5b9bd5", "#a5a5a5", C_ALT]
    for i, (m, lab) in enumerate(models):
        xs = np.arange(3) + (i - 1.5) * w
        ax.bar(xs, vals[:, i], w * 0.92, color=cols[i], label=lab)
        for g, (xx, v) in enumerate(zip(xs, vals[:, i])):
            ax.text(xx, v + 0.6, f"{v:.2f}" if g == 0 else f"{v:.1f}", ha="center",
                    va="bottom", fontsize=6.2, rotation=90)
    ax.set_xticks(np.arange(3), groups)
    ax.set_ylim(60, 110)
    ax.set_ylabel("balanced accuracy (%)\nvalidation split")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2),
              fontsize=6.8)
    save(fig, "fig7_sp03")


if __name__ == "__main__":
    fig_hls()
    fig_latency()
    fig_confusion_vote()
    fig_noise()
    fig_sp03()
    print("figures written to", OUT)
