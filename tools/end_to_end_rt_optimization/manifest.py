"""SHA-256 manifest of the optimization evidence plus the original evidence it relies on.

    python -m tools.end_to_end_rt_optimization.manifest
"""
from __future__ import annotations

import json
from pathlib import Path

from tools.end_to_end_rt.manifest import files_under, sha

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "experiments" / "end_to_end_rt_optimization" / "evidence_manifest.json"
NEW = ["artifacts/experiments/end_to_end_rt_optimization", "tools/end_to_end_rt_optimization",
       "tests/end_to_end_rt_optimization", "docs/reports/end_to_end_rt_optimization.md",
       "docs/reports/end_to_end_rt_optimization_summary.md", "docs/reports/end_to_end_rt_optimization_fa.md"]
ORIGINAL = ["artifacts/experiments/end_to_end_rt/physical/20261220_131432_rt_periodic30k",
            "artifacts/experiments/end_to_end_rt/physical/20261220_122700_v3_stage100k",
            "artifacts/experiments/end_to_end_rt/physical/20261220_130305_v4_stage30k",
            "artifacts/experiments/end_to_end_rt/evidence_manifest.json",
            "docs/reports/end_to_end_real_time_audit.md",
            "artifacts/results/onchip_preprocess_20261109/csim_raw_argmax/csim_logits.txt",
            "artifacts/results/noiseaug_int10_20261111/csim_raw_argmax/csim_logits.txt",
            "artifacts/results/seq256_dma_vote_z7020_20261110/hls_reports/transformer_top_csynth.rpt",
            "artifacts/results/seq256_dma_vote_z7020_20261110/vivado_reports/post_route_utilization.rpt",
            "artifacts/research/B04_20261114/b04_build/hls_reports/transformer_core_csynth.rpt",
            "pynq/fault_classifier.py", "host/temporal_vote.py"]


def main():
    res = {"new": {}, "original": {}}
    for group, roots in (("new", NEW), ("original", ORIGINAL)):
        for r in roots:
            if not (REPO / r).exists():
                continue
            for f in files_under(r):
                if f.resolve() == OUT.resolve() or f.suffix in (".exe",) or "__pycache__" in f.parts:
                    continue
                res[group][str(f.relative_to(REPO)).replace("\\", "/")] = {"sha256": sha(f), "bytes": f.stat().st_size}
    OUT.write_text(json.dumps(res, indent=1))
    print(len(res["new"]), "new,", len(res["original"]), "original files")


if __name__ == "__main__":
    main()
