"""Post-process one native-client run (PC logs + board server logs) into metrics.

Contracts (all on the PC clock unless stated):
  D_window_ready   R_k -> result at PC      (R_k = end of acquisition of window k; the
                                              original complete-window contract, deadline 20.48 ms)
  first_sample     A_k -> result at PC      (= P + D_window_ready)
  release_lateness last chunk send start - its availability time (PC)
  board_*          board clock differences only

    python -m tools.end_to_end_rt_optimization.analyze <run_dir>
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from tools.end_to_end_rt import analysis as A

RES = struct.Struct("<IIbbb4h8dIH")
PC_COLS = ["A", "R", "first_ss", "last_ss", "last_se", "rx", "nudge"]
RES_KEYS = ["seq", "idx", "cls", "vote_class", "vote_count", "l0", "l1", "l2", "l3",
            "b_first_rx", "b_last_hdr", "b_last_rx", "b_start", "b_send_done", "b_done", "b_vote",
            "b_tx", "chunks", "flags"]
REPO = Path(__file__).resolve().parents[2]


def read_meta(p):
    m = {}
    for line in Path(p).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            m[k] = v
    return m


def load_run(d):
    d = Path(d)
    meta = read_meta(d / "client_meta.txt")
    n = int(meta["n_total"])
    pc = np.fromfile(d / "client_pc.bin", dtype=np.float64).reshape(n, len(PC_COLS))
    raw = np.fromfile(d / "client_res.bin", dtype=np.uint8).reshape(n, RES.size)
    order = np.fromfile(d / "client_order.bin", dtype=np.uint32)
    got = np.isfinite(pc[:, PC_COLS.index("rx")])
    B = {k: np.full(n, np.nan) for k in RES_KEYS}
    for s in np.nonzero(got)[0]:
        for k, v in zip(RES_KEYS, RES.unpack(raw[s].tobytes())):
            B[k][s] = v
    P = {c: pc[:, i] for i, c in enumerate(PC_COLS)}
    return meta, n, P, B, order, got


def correctness(n, B, got, order, ref_path, vote_k, warm_start_seq=0):
    from host.temporal_vote import vote_sequence
    from tools.end_to_end_rt.pc_client import load_reference
    ref = load_reference(ref_path)
    ok_cls = ok_lg = 0
    for s in np.nonzero(got)[0]:
        lg_ref, c_ref = ref[int(B["idx"][s])]
        ok_cls += int(B["cls"][s]) == c_ref
        ok_lg += tuple(int(B[k][s]) for k in ("l0", "l1", "l2", "l3")) == lg_ref
    # the FPGA vote history starts empty at overlay load and follows the processed stream
    seqs = [int(s) for s in order]
    vs = vote_sequence([int(B["cls"][s]) for s in seqs], vote_k)
    ok_vote = sum(int(B["vote_class"][s]) == v[0] and int(B["vote_count"][s]) == v[1]
                  for s, v in zip(seqs, vs))
    m = int(got.sum())
    return {"checked": m, "class_equal_ref": int(ok_cls), "logits_equal_ref": int(ok_lg),
            "vote_equal_ref": int(ok_vote),
            "all_equal": bool(m == ok_cls == ok_lg == ok_vote and m > 0)}


def analyze(d, ref_path, warmup, vote_k=5):
    d = Path(d)
    meta, n, P, B, order, got = load_run(d)
    srv = json.loads((d / "out" / "summary.json").read_text()) if (d / "out" / "summary.json").exists() else {}
    seq = A.sequence_checks(np.arange(n), order)
    outputs = correctness(n, B, got, order, ref_path, vote_k)
    acc = slice(warmup, n)
    ms = lambda x: x * 1e3                                    # noqa: E731
    D = ms(P["rx"] - P["R"])
    first = ms(P["rx"] - P["A"])
    rel_late = ms(P["last_ss"] - P["R"])                     # last chunk availability = R_k
    nch = int(meta["chunk_samples"])
    aborted = meta.get("error") or srv.get("aborted") or None
    errors = int(meta.get("end_errors", "0") or 0) + int(srv.get("errors", 0) or 0)
    summ = A.summarize(D[acc], A.PERIOD_MS, seq=seq, dropped=int((~got).sum()),
                       outputs_ok=outputs["all_equal"], aborted=aborted)
    stages = {
        "pc_release_lateness_last_chunk": rel_late,
        "pc_last_send_call": ms(P["last_se"] - P["last_ss"]),
        "board_last_chunk_receive": ms(B["b_last_rx"] - B["b_last_hdr"]),
        "board_window_wait": ms(B["b_start"] - B["b_last_rx"]),
        "board_mm2s": ms(B["b_send_done"] - B["b_start"]),
        "board_fpga_s2mm": ms(B["b_done"] - B["b_send_done"]),
        "board_class_vote_read": ms(B["b_vote"] - B["b_done"]),
        "board_last_rx_to_tx": ms(B["b_tx"] - B["b_last_rx"]),
        "board_first_rx_to_last_rx": ms(B["b_last_rx"] - B["b_first_rx"]),
    }
    # everything that is neither PC release lateness nor board time: wire + both stacks + PC rx
    stages["network_and_stacks"] = D - rel_late - stages["board_last_chunk_receive"] - \
        ms(B["b_tx"] - B["b_last_rx"])
    occ = A.queue_occupancy(P["R"][got], P["rx"][got]) if got.any() else np.array([0])
    wire_bytes = n * (1024 * 8 * (3 if meta["fmt"] == "p24" else 4) + (1024 // nch) * 13)
    rep = {
        "dir": str(d.relative_to(REPO)) if d.is_absolute() and REPO in d.parents else str(d),
        "meta": meta, "server": srv, "n_total": n, "warmup": warmup, "received": int(got.sum()),
        "sequence": seq, "outputs": outputs, "aborted": aborted, "protocol_errors": errors,
        "D_window_ready_to_result": summ,
        "first_sample_to_result_ms": A.percentiles(first[acc][np.isfinite(first[acc])]),
        "stages_ms": {k: A.percentiles(v[acc][np.isfinite(v[acc])]) for k, v in stages.items()},
        "throughput_results_per_s": A.throughput(P["rx"][acc][np.isfinite(P["rx"][acc])]),
        "required_windows_per_s": 1000.0 / A.PERIOD_MS,
        "queue_occupancy_pc_max": int(occ.max()),
        "stale_over_2P": int(np.sum(D[acc] > 2 * A.PERIOD_MS)),
        "wire_payload_bytes_total": int(wire_bytes),
        "pc_cpu_s": float(meta.get("cpu_s", "nan")), "board_cpu_s": srv.get("cpu_s"),
    }
    (d / "analysis.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep, D, P, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--vote-k", type=int, default=5)
    a = ap.parse_args()
    rep, *_ = analyze(a.run_dir, a.reference, a.warmup, a.vote_k)
    s = rep["D_window_ready_to_result"]
    print(json.dumps({"received": rep["received"], "seq": rep["sequence"], "outputs": rep["outputs"],
                      "aborted": rep["aborted"], "latency_ms": s["latency_ms"],
                      "deadline": s["deadline"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
