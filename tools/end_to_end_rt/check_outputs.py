"""Check the board outputs recorded by rt_stage_runner (class, logits, vote) against the
deployment's C-model reference and the Python temporal-vote reference.

    python -m tools.end_to_end_rt.check_outputs <run_dir> <csim_logits.txt>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from host.temporal_vote import vote_sequence
from tools.end_to_end_rt.pc_client import load_reference


def check(run_dir, ref_path):
    z = np.load(Path(run_dir) / "out" / "rt_stage_raw.npz")
    s = json.loads((Path(run_dir) / "out" / "summary.json").read_text())
    ref = load_reference(ref_path)
    idx = z["window_index"]
    ref_logits = np.array([ref[int(i)][0] for i in idx])
    ref_cls = np.array([ref[int(i)][1] for i in idx])
    res = {"run_dir": str(run_dir), "reference": str(ref_path), "checked": int(len(idx)),
           "class_equal_ref": int((z["cls"] == ref_cls).sum()),
           "logits_equal_ref": int((z["logits"] == ref_logits).all(axis=1).sum())}
    if s.get("has_vote"):
        vs = vote_sequence([int(c) for c in z["cls"]], s["vote_k"])
        res["vote_equal_ref"] = int(sum(int(a) == v[0] and int(b) == v[1]
                                        for a, b, v in zip(z["vote_class"], z["vote_count"], vs)))
    res["all_equal"] = all(v == res["checked"] for k, v in res.items() if k.endswith("_equal_ref"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("reference")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = check(a.run_dir, a.reference)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
