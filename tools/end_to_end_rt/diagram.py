"""Architecture / timing-boundary diagrams (matplotlib; generated, not hand-drawn).

    python -m tools.end_to_end_rt.diagram --out artifacts/experiments/end_to_end_rt/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
COL = {"pc": "#2a78d6", "net": "#eda100", "arm": "#1baf7a", "fpga": "#eb6834", "sensor": "#6250d6"}


def box(ax, x, y, w, h, text, col, fs=7.5):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=col + "22", ec=col, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, x0, y0, x1, y1, col=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, shrinkA=0, shrinkB=0))


def bracket(ax, x0, x1, y, label, col=INK):
    ax.plot([x0, x0, x1, x1], [y - 0.08, y, y, y - 0.08], color=col, lw=0.9)
    ax.text((x0 + x1) / 2, y + 0.07, label, ha="center", va="bottom", fontsize=7, color=col)


def pipeline(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(15, 6.2))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(-0.3, 6.4)
    ax.axis("off")
    f.patch.set_facecolor(SURF)
    y = 2.4
    stages = [
        (0.1, "Window source\n(MAFAULDA replay\non PC / RAM preload;\nno physical sensor)", "sensor", 1.5),
        (1.8, "PC sender\nabsolute release\nt_rel = T0+k·20.48 ms\n(Windows, Python)", "pc", 1.5),
        (3.5, "Ethernet 100 Mb/s\nTCP, 32 KiB/window\n≈2.7 ms on the wire", "net", 1.4),
        (5.1, "ARM RECEIVER proc.\nCPU0, FIFO 40\n4-slot ring\n(backpressure)", "arm", 1.5),
        (6.8, "ARM INFERENCE proc.\nCPU1, FIFO 50\ncopy→DMA buffer\nbusy-poll DMA wait", "arm", 1.6),
        (8.6, "FPGA (PL, 100 MHz)\nraw ingress z-score+INT10\n→ Transformer → argmax\n→ temporal vote k=5", "fpga", 1.9),
        (10.7, "ARM: class + vote\nregister read →\nresult record\n(TCP send)", "arm", 1.5),
        (12.4, "PC receiver thread\n→ bounded queue\n→ Tk GUI tick (1 ms)\n→ update_idletasks", "pc", 1.6),
        (14.15, "Display\n(DWM, monitor\nscan-out)\nnot measured", "pc", 1.0),
    ]
    for x, t, c, w in stages:
        box(ax, x, y, w, 1.45, t, COL[c], fs=7.2)
    for (x0, _, _, w0), (x1, _, _, _) in zip(stages[:-1], stages[1:]):
        arrow(ax, x0 + w0, y + 0.72, x1, y + 0.72)
    # clocks
    ax.text(2.55, 1.95, "PC clock (QPC)", ha="center", fontsize=7, color=COL["pc"])
    ax.text(8.4, 1.95, "board clock (CLOCK_MONOTONIC) — never subtracted from PC time",
            ha="center", fontsize=7, color=COL["arm"])
    ax.text(9.55, 1.6, "FPGA cycles: HLS latency 1,502,103–1,504,183 cyc (V3) = 15.02–15.04 ms",
            ha="center", fontsize=7, color=COL["fpga"])
    ax.text(13.2, 1.95, "PC clock (QPC)", ha="center", fontsize=7, color=COL["pc"])
    # contracts
    bracket(ax, 8.6, 10.5, 4.15, "A  FPGA computation (HLS bound)")
    bracket(ax, 6.8, 12.2, 4.6, "B  board boundary: window in board RAM → class+vote available")
    bracket(ax, 1.8, 14.0, 5.05, "C / D  PC-to-board-to-PC: window ready (t_rel) → result received at PC")
    bracket(ax, 1.8, 14.0, 5.5, "E  window ready → GUI update submitted (update_idletasks returned)")
    bracket(ax, 1.8, 15.15, 5.95, "F  window ready → pixels visible (NOT measurable without an optical sensor)")
    ax.text(0.1, 0.9, "G  first physical sample → result  =  20.48 ms acquisition (window must be complete)  +  D",
            fontsize=7.5, color=INK)
    ax.text(0.1, 0.45, "H  physical fault onset → stable voted decision  =  partial window + ≥3 consecutive correct "
                       "windows for vote k=5 (classifier-behaviour assumption)  +  D", fontsize=7.5, color=INK)
    ax.text(0.1, 0.0, "Queues: PC send buffer · TCP buffers (both ends) · board 4-slot ring · PC result queue (1,024) · "
                      "Tk event queue.   Threads/processes as labelled.", fontsize=7, color=MUTED)
    f.savefig(out / "fig00_architecture_timing_boundaries.png", dpi=200, bbox_inches="tight",
              facecolor=SURF)
    plt.close(f)


def versions(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [
        ("V1 (dma16 / argmax)", "PC: z-score + INT10 offline → SD file", "FPGA: aggregation, Transformer, [argmax]",
         "board-RAM RT: 0/100k (max 16.56 ms); SD/gzip loop: 723 slow iterations"),
        ("V2 (raw core)", "raw 24-bit codes", "FPGA: z-score + INT10 + Transformer + argmax",
         "board-RAM RT 0/30k (identity not recorded)"),
        ("V3 (raw + vote k=5)", "raw 24-bit codes", "V2 + temporal majority vote in logic",
         "board-RAM RT 0/1.4M asserted (identity not recorded); SP-E2E: identity-proven runs"),
        ("V4 (V3 HW, noise-aug weights)", "raw 24-bit codes", "same HW as V3, different weights/BIT",
         "no deadline evidence before this study"),
    ]
    f, ax = plt.subplots(figsize=(14, 2.6))
    ax.axis("off")
    t = ax.table(cellText=[list(r) for r in rows], colLabels=["version", "input", "FPGA does",
                                                               "timing evidence (pre-study)"],
                 loc="center", cellLoc="left", colWidths=[0.16, 0.2, 0.28, 0.36])
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.5)
    f.savefig(out / "fig00b_versions.png", dpi=200, bbox_inches="tight")
    plt.close(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pipeline(out)
    versions(out)


if __name__ == "__main__":
    main()
