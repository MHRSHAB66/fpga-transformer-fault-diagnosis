"""Result display for the PC -> board -> PC experiments (research tool; separate process).

The native client publishes every received result over localhost UDP (RT_GUI_UDP_PORT). This
process never touches the communication path. Policy: LATEST RESULT -- a reader thread keeps only
the newest result; the Tk loop shows it on its next tick. Results replaced before being shown are
COUNTED as skipped (never hidden). The deadline verdict of the classification path is computed
from the client's receive timestamps, not from this display.

Per displayed result (all time.perf_counter = QueryPerformanceCounter, one PC clock):
  t_rx      result received by the client           (from the datagram)
  t_gui_rx  datagram read by the GUI reader thread  ("GUI event scheduled")
  t_exec    widgets updated (label.config returned) ("GUI update executed")
  t_submit  update_idletasks() returned             ("render submitted" to the window system)
Pixel visibility is NOT measured (needs an optical sensor); at the display refresh rate R it
follows t_submit by up to ~1-2 refresh periods (compositor), which is reported as an estimate.

    python -m tools.end_to_end_rt_optimization.gui_monitor --port 50790 --out <dir> [--tick-ms 1]
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np

DG = struct.Struct("<Ibbbxd")
NAMES = ["normal", "imbalance", "misalignment", "bearing"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tick-ms", type=int, default=1)
    ap.add_argument("--max-s", type=float, default=7200)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", a.port))
    lock = threading.Lock()
    latest = [None]                     # (seq, cls, vc, vn, t_rx, t_gui_rx)
    stats = {"received": 0, "skipped": 0, "ended": False}
    skipped_seqs = []

    def reader():
        while True:
            b, _ = sock.recvfrom(64)
            t = time.perf_counter()
            seq, cls, vc, vn, t_rx = DG.unpack(b[:DG.size])
            if seq == 0xFFFFFFFF:
                stats["ended"] = True
                return
            with lock:
                if latest[0] is not None:
                    stats["skipped"] += 1
                    skipped_seqs.append(latest[0][0])
                latest[0] = (seq, cls, vc, vn, t_rx, t)
                stats["received"] += 1

    threading.Thread(target=reader, daemon=True).start()
    import tkinter as tk
    root = tk.Tk()
    root.title("FPGA fault diagnosis: latest result (research monitor)")
    cls_lab = tk.Label(root, text="waiting", font=("Segoe UI", 34, "bold"), width=16)
    cls_lab.pack(padx=16, pady=(16, 4))
    vote_lab = tk.Label(root, text="", font=("Segoe UI", 16), width=40)
    vote_lab.pack()
    age_lab = tk.Label(root, text="", font=("Consolas", 12), width=50)
    age_lab.pack(pady=(4, 12))
    rows = []
    shown = [None]
    t_start = time.perf_counter()

    def tick():
        with lock:
            item, latest[0] = latest[0], None
        now = time.perf_counter()
        if item is not None:
            seq, cls, vc, vn, t_rx, t_g = item
            cls_lab.config(text=NAMES[cls] if 0 <= cls < 4 else "?")        # update in place
            vote_lab.config(text="vote %s (%d/5)  window #%d" % (NAMES[vc] if 0 <= vc < 4 else "-", vn, seq))
            t_exec = time.perf_counter()
            root.update_idletasks()
            t_sub = time.perf_counter()
            rows.append((seq, t_rx, t_g, t_exec, t_sub))
            shown[0] = (seq, t_rx)
        if shown[0] is not None:                                            # age of the latest result
            age_lab.config(text="result age %6.1f ms   shown %d  skipped %d"
                           % ((now - shown[0][1]) * 1e3, len(rows), stats["skipped"]))
        if (stats["ended"] and latest[0] is None) or now - t_start > a.max_s:
            root.after(300, root.destroy)
            return
        root.after(a.tick_ms, tick)

    root.after(a.tick_ms, tick)
    root.mainloop()
    r = np.array(rows, dtype=np.float64) if rows else np.zeros((0, 5))
    np.savez(out / "gui_raw.npz", seq=r[:, 0], t_rx=r[:, 1], t_gui_rx=r[:, 2], t_exec=r[:, 3],
             t_submit=r[:, 4], skipped_seqs=np.array(skipped_seqs))
    (out / "gui_summary.json").write_text(json.dumps(
        {"received": stats["received"], "shown": len(rows), "skipped": stats["skipped"],
         "tick_ms": a.tick_ms, "policy": "latest-result"}, indent=1))


if __name__ == "__main__":
    main()
