"""Evidence manifest (SHA-256) for SP-E2E-RT: new evidence + historical evidence relied on.

    python -m tools.end_to_end_rt.manifest --out artifacts/experiments/end_to_end_rt/evidence_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NEW_ROOTS = ["artifacts/experiments/end_to_end_rt"]
HISTORICAL = [
    "artifacts/results/hard_rt_20261024", "artifacts/results/hard_rt_preempt_rt_20261024",
    "artifacts/results/raw_core_board_rt_20261109_234531", "artifacts/results/raw_core_board_rt_20261111_133749",
    "artifacts/results/raw_core_board_rt_20261111_141343", "artifacts/results/raw_core_board_rt_20261111_173322",
    "artifacts/research/S01_20261113", "artifacts/results/fpga_realtime_bench_20261022/board_full_pipelined",
    "artifacts/results/fpga_realtime_bench_20261022/board_full_baseline",
    "artifacts/results/fpga_realtime_bench_20261022/realtime_verdict.json",
    "artifacts/results/e2e_demo_gui_20261024_231859", "artifacts/results/e2e_demo_gui_20261024_233000",
    "artifacts/results/seq256_dma_vote_z7020_20261110/hls_reports/transformer_top_csynth.rpt",
    "artifacts/results/seq256_dma_vote_noiseaug_z7020_20261111/hls_reports/transformer_top_csynth.rpt",
    "docs/reports/hard_rt_acceptance_criterion_20261024.md", "docs/reports/e2e_hard_rt_criterion_20261024.md",
    "docs/reports/e2e_hard_rt_verdict_20261024.md", "docs/reports/hard_rt_calibration_power_20261024.md",
    "docs/reports/hard_rt_longrun_preempt_rt_20261024.md", "docs/reports/hard_rt_preempt_rt_comparison_20261024.md",
    "docs/reports/consolidated_results_20261022.md", "docs/reports/paper_readiness_review_20261110.md",
    "tools/board/fpga_rt_acceptance.py", "pynq/fault_classifier.py",
]


def files_under(p):
    p = REPO / p
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    outp = Path(a.out).resolve()
    res = {"new": {}, "historical": {}}
    for group, roots in (("new", NEW_ROOTS), ("historical", HISTORICAL)):
        for r in roots:
            for f in files_under(r):
                if f.resolve() == outp:
                    continue
                res[group][str(f.relative_to(REPO)).replace("\\", "/")] = {
                    "sha256": sha(f), "bytes": f.stat().st_size}
    outp.write_text(json.dumps(res, indent=1))
    print({k: len(v) for k, v in res.items()})


if __name__ == "__main__":
    main()
