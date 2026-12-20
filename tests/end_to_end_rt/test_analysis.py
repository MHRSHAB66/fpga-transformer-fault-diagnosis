"""Unit tests of the end-to-end real-time metrics (no hardware)."""
import math

import numpy as np

from tools.end_to_end_rt import analysis as A
from tools.end_to_end_rt import simulate as S


def test_percentiles_only_when_sample_supports_them():
    assert "p99.9" not in A.percentiles(np.arange(999.0))
    assert "p99.9" in A.percentiles(np.arange(1000.0))
    assert "p99.99" not in A.percentiles(np.arange(9999.0))
    p = A.percentiles([1.0, 2.0, 3.0])
    assert p["min"] == 1 and p["max"] == 3 and p["median"] == 2


def test_deadline_stats_counts_consecutive_and_lateness():
    lat = [10, 25, 30, 10, 21, 22, 23, 5]
    d = A.deadline_stats(lat, 20.0)
    assert d["misses"] == 5 and d["max_consecutive_misses"] == 3
    assert math.isclose(d["max_lateness_ms"], 10.0) and math.isclose(d["margin_ms"], -10.0)


def test_zero_miss_bound_rule_of_three_and_dependence():
    b = A.zero_miss_upper_bound(100000, 0)
    assert math.isclose(b["upper_iid"], 1 - 0.05 ** (1 / 100000), rel_tol=1e-9)
    assert abs(b["upper_iid"] - 3e-5) < 1e-6
    dep = A.zero_miss_upper_bound(100000, 0, rho=0.5)
    assert dep["upper_ar1_adjusted"] > dep["upper_iid"]       # dependence weakens the bound
    assert A.zero_miss_upper_bound(1000, 3)["upper_iid"] > 3 / 1000


def test_sequence_checks_detect_every_integrity_failure():
    s = A.sequence_checks(range(6), [0, 1, 3, 2, 3, 9])
    assert s["missing"] == 2 and s["duplicates"] == 1 and s["out_of_order"] == 1
    assert s["unexpected"] == 1


def test_verdict_never_calls_a_lossy_run_compliant():
    ok = A.verdict([10, 11], 20.48)
    assert ok["class"] == "EMPIRICAL_DEADLINE_COMPLIANCE"
    lossy = A.verdict([10, 11], 20.48, dropped=1)
    assert lossy["class"] == "INVALID_FOR_ZERO_MISS_CLAIM"
    seq = A.sequence_checks(range(3), [0, 2])
    assert A.verdict([10, 11], 20.48, seq=seq)["class"] == "INVALID_FOR_ZERO_MISS_CLAIM"
    assert A.verdict([10, 30], 20.48)["class"] == "DEMONSTRATED_DEADLINE_VIOLATIONS"


def test_queue_occupancy():
    occ = A.queue_occupancy([0, 1, 2, 3], [0.5, 4.0, 4.5, np.nan])
    assert list(occ) == [1, 1, 2, 3]


def test_lindley_backlog_and_recovery_match_theory():
    c = np.full(200, 16.0)
    c[50] += 100.0
    resp, rel, fin = S.fifo_response(c, 20.48)
    misses = int((resp > 20.48).sum())
    # backlog after the stall = 116 - 20.48; slack per window = 4.48 ms
    assert misses == S.recovery_windows(116 - 20.48, 16.0, 20.48)
    assert resp[-1] == 16.0


def test_coordinated_omission_hides_misses_in_naive_measurement():
    d = S.coordinated_omission_demo()
    assert d["true_misses"] > 10 and d["naive_misses"] == 1


def test_pipeline_bound_requires_each_stage_below_period():
    assert S.pipeline_bound([2.7, 16.6, 1.0], 20.48) == 20.3
    assert S.pipeline_bound([21.0], 20.48) is None
