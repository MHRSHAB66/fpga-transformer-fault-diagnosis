"""Phase-2 analysis: the phase-1 contract D (window ready R_k -> result received by the PC
application over TCP) unchanged, plus

  D_udp       R_k -> the same result received over the independent UDP path (if enabled)
  D_first     R_k -> min(TCP, UDP): the earliest application availability (UDP records are
              byte-compared with the TCP records; a missing UDP datagram is a failure of D_udp)
  board RTT   board clock: result handed to the board TCP stack -> PC's ACK covering it seen on
              the board (SIOCOUTQ == 0). Spikes here locate a delay BEFORE the PC TCP stack
              acknowledged the data (board TX, wire, PC NIC/driver/DPC); spikes only in the PC
              application timestamp locate it after TCP (PC wake-up / scheduling).

Per-miss attribution with evidence levels (see report):
  board          board clock alone (last chunk -> result sent) exceeds its normal range: CONFIRMED
  result_before_pc_tcp   network excess AND board RTT excess              : STRONGLY SUPPORTED
  result_after_pc_tcp    network excess, board RTT normal, ACK seen early : STRONGLY SUPPORTED
  pc_release     last chunk released late (PC clock)                      : CONFIRMED
  uplink         excess on PC->board direction (offset-free one-way)      : SUPPORTED
  unknown        otherwise

    python -m tools.end_to_end_rt_tail_latency.analyze_tail <run_dir> --reference <csim_logits.txt>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.end_to_end_rt import analysis as A
from tools.end_to_end_rt_optimization.analyze import RES, analyze, load_run


def oneway_relative(x, t):
    """Offset/drift-free one-way delay variation: subtract a linear fit of the 1st-percentile
    envelope (clock offset + rate difference), then the 1st percentile. Valid only for variation."""
    ok = np.isfinite(x)
    blocks = np.array_split(np.nonzero(ok)[0], 20)
    bx = np.array([np.median(t[b]) for b in blocks])
    by = np.array([np.percentile(x[b], 1) for b in blocks])
    c = np.polyfit(bx, by, 1)
    r = (x - np.polyval(c, t)) * 1e3
    return r - np.nanpercentile(r, 1), c[0]


def analyze_tail(d, ref, warmup, vote_k=5):
    d = Path(d)
    rep, D, P, B = analyze(d, ref, warmup, vote_k)
    meta, n, P, B, order, got = load_run(d)
    z = np.load(d / "out" / "server_raw.npz")
    srv = {k: z[k] for k in z.files}
    acc = np.arange(n) >= warmup
    out = {"phase1_analysis": rep}
    # ---------- UDP path
    udp_file = d / "client_udp.bin"
    if udp_file.exists():
        t_udp = np.fromfile(udp_file, dtype=np.float64)
        ures = np.fromfile(d / "client_udpres.bin", dtype=np.uint8).reshape(n, RES.size)
        tres = np.fromfile(d / "client_res.bin", dtype=np.uint8).reshape(n, RES.size)
        have_u = np.isfinite(t_udp)
        both = have_u & got
        same = int(np.sum([np.array_equal(ures[i], tres[i]) for i in np.nonzero(both)[0]]))
        Du = (t_udp - P["R"]) * 1e3
        Df = np.fmin(np.where(got, D, np.nan), np.where(have_u, Du, np.nan))
        out["udp"] = {"received": int(have_u.sum()), "missing": int((~have_u).sum()),
                      "records_identical_to_tcp": same, "compared": int(both.sum()),
                      "D_udp": A.summarize(Du[acc], A.PERIOD_MS, dropped=int((~have_u[acc]).sum()),
                                           outputs_ok=same == int(both.sum())),
                      "D_first_available": A.summarize(Df[acc], A.PERIOD_MS),
                      "udp_minus_tcp_ms": A.percentiles((Du - D)[acc & both])}
    else:
        Du = np.full(n, np.nan)
    # ---------- board RTT of the result (board clock)
    seq_srv = srv["seq"].astype(int)
    rtt = np.full(n, np.nan)
    if "t_ack" in srv:
        ta = srv["t_ack"]
        v = ta > 0
        rtt[seq_srv[v]] = (ta[v] - srv["t_tx"][v]) * 1e3
        out["board_result_rtt_ms"] = A.percentiles(rtt[acc & np.isfinite(rtt)])
        out["board_result_rtt_observed"] = int(np.isfinite(rtt[acc]).sum())
    # ---------- components
    rel = (P["last_ss"] - P["R"]) * 1e3
    brx = (B["b_last_rx"] - B["b_last_hdr"]) * 1e3
    board = (B["b_tx"] - B["b_last_rx"]) * 1e3
    bwait = (B["b_start"] - B["b_last_rx"]) * 1e3            # queueing behind the previous window
    bproc = (B["b_tx"] - B["b_start"]) * 1e3                 # board processing of this window
    net = D - rel - brx - board
    t = P["R"] - P["R"][0]
    up, drift_up = oneway_relative(B["b_last_hdr"] - P["last_ss"], t)
    dn, drift_dn = oneway_relative(P["rx"] - B["b_tx"], t)
    med_board = np.nanmedian(board[acc])
    med_proc = np.nanmedian(bproc[acc])
    med_rtt = np.nanmedian(rtt[acc]) if np.isfinite(rtt[acc]).any() else np.nan
    p99_rtt = np.nanpercentile(rtt[acc], 99) if np.isfinite(rtt[acc]).any() else np.nan
    miss = np.nonzero(acc & (D > A.PERIOD_MS))[0]
    rows, causes = [], {}
    for i in miss:
        ex = {"pc_release": rel[i], "board": bproc[i] - med_proc + max(0.0, brx[i] - 0.2),
              "queue": bwait[i], "uplink": up[i], "downlink_or_pc_rx": dn[i]}
        top = max(ex, key=ex.get)
        if top == "board":
            cause, level = "board_processing_stall", "CONFIRMED (board clock)"
        elif top == "queue":
            cause, level = "queued_behind_earlier_late_window", "CONFIRMED (board clock: DMA busy)"
        elif top == "pc_release":
            cause, level = "pc_release", "CONFIRMED (PC clock)"
        elif top == "uplink":
            cause, level = "uplink_pc_to_board", "SUPPORTED (offset-free one-way)"
        elif np.isfinite(rtt[i]) and rtt[i] > p99_rtt + 1.0:
            cause, level = "result_before_pc_tcp", "STRONGLY SUPPORTED (board RTT excess)"
        elif np.isfinite(rtt[i]):
            cause, level = "result_after_pc_tcp", "STRONGLY SUPPORTED (board RTT normal)"
        else:
            cause, level = "result_path_unresolved", "SUSPECTED (no ACK sample)"
        causes[cause] = causes.get(cause, 0) + 1
        rows.append({"seq": int(i), "D_ms": float(D[i]), "D_udp_ms": float(Du[i]),
                     "pc_release_ms": float(rel[i]), "board_last_chunk_rx_ms": float(brx[i]),
                     "board_last_rx_to_tx_ms": float(board[i]),
                     "board_queue_wait_ms": float(bwait[i]), "board_processing_ms": float(bproc[i]), "network_ms": float(net[i]),
                     "uplink_excess_ms": float(up[i]), "downlink_excess_ms": float(dn[i]),
                     "board_result_rtt_ms": float(rtt[i]), "cause": cause, "evidence": level})
    out["miss_attribution"] = {"counts": causes, "misses": rows, "board_median_ms": float(med_board),
                               "board_rtt_median_ms": float(med_rtt), "board_rtt_p99_ms": float(p99_rtt),
                               "clock_rate_difference_ppm": [float(drift_up * 1e6), float(drift_dn * 1e6)]}
    s = rep["D_window_ready_to_result"]
    out["headline"] = {"dir": d.name, "received": rep["received"], "sequence": rep["sequence"],
                       "outputs": rep["outputs"], "aborted": rep["aborted"],
                       "D_latency_ms": s["latency_ms"], "D_deadline": s["deadline"],
                       "udp": {k: out["udp"][k] for k in ("received", "missing", "records_identical_to_tcp")}
                       if "udp" in out else None,
                       "D_udp_misses": out["udp"]["D_udp"]["deadline"]["misses"] if "udp" in out else None,
                       "D_first_misses": out["udp"]["D_first_available"]["deadline"]["misses"] if "udp" in out else None,
                       "miss_causes": causes, "board_rtt_ms": out.get("board_result_rtt_ms"),
                       "server_cpu_s": rep["board_cpu_s"], "temp_c": (rep.get("server") or {}).get("temp_c")}
    (d / "analysis_tail.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--warmup", type=int, default=200)
    a = ap.parse_args()
    print(json.dumps(analyze_tail(a.run_dir, a.reference, a.warmup)["headline"], indent=1, default=float))


if __name__ == "__main__":
    main()
