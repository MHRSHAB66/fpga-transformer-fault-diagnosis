"""SP03 follow-up protocols: disjoint parts, every class where the pre-registration requires it,
and the bearing-35 g / imbalance-35 g confound variants keep the other 35 g level in training."""
import json
from pathlib import Path

import numpy as np

from tools.research.sp03f_harness import _aggregate, metrics, cm_of, protocol_files

META = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "research" / "SP03_20261218"
                   / "runs" / "r1" / "cache_meta.json").read_text())
LAB = np.array([f["label"] for f in META["files"]])
COND = np.array([f["cond"] for f in META["files"]])


def test_protocols_disjoint_and_complete():
    for p in ("random_p2", "speed_mid", "sev_mid", "sev_max_nmid", "bear35", "imb35"):
        tr, se, re = protocol_files(META, p)
        assert not set(tr) & set(se) and not set(tr) & set(re) and not set(se) & set(re), p
        assert set(np.bincount(LAB[tr], minlength=4).nonzero()[0]) == {0, 1, 2, 3}, p
        assert set(np.bincount(LAB[se], minlength=4).nonzero()[0]) == {0, 1, 2, 3}, p


def test_random_p2_reports_original_validation_only():
    tr, se, re = protocol_files(META, "random_p2")
    split = np.array([f["split"] for f in META["files"]])
    assert (split[re] == "val").all() and (split[tr] == "train").all() and (split[se] == "train").all()
    assert len(re) == 195 and len(se) + len(tr) == 1365


def test_confound_variants():
    tr, _, re = protocol_files(META, "bear35")
    assert (LAB[re] == 3).all() and all(c.endswith("/35g") for c in COND[re])
    assert (COND[tr] == "imbalance/35g").sum() > 0
    tr, _, re = protocol_files(META, "imb35")
    assert (COND[re] == "imbalance/35g").all()
    assert sum(c.endswith("/35g") and l == 3 for c, l in zip(COND[tr], LAB[tr])) > 0


def test_nested_subsets():
    a = set(protocol_files(META, "random_p2", 0.05, 1)[0])
    b = set(protocol_files(META, "random_p2", 0.25, 1)[0])
    assert a < b


def test_mean_aggregation_and_metrics():
    import torch
    z = torch.arange(16, dtype=torch.float32).view(1, 8, 2)
    assert torch.allclose(_aggregate(z, 4, "mean")[0, :, 0], torch.tensor([3.0, 11.0]))
    m = metrics(cm_of([3, 3, 1], [3, 3, 3]))
    assert abs(m["balanced_accuracy"] - 2 / 3) < 1e-12        # only the present class counts
