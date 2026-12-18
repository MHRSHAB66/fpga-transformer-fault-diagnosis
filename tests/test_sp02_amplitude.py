"""Data-free checks of the SP02 amplitude-aware model and metrics."""
import numpy as np
import torch

from src.evaluation_metrics import fault_vs_normal_summary
from tools.research.sp02_amplitude import (
    MODEL_CFG, amp_feature, boot_diff, boot_indices, build_models, fit_standardizer,
    metrics_from_cm, op_counts, per_file_cm, tokens_from_raw)


def test_amplitude_model_equals_control_at_init_and_adds_128_params():
    Base, Amp = build_models()
    torch.manual_seed(0)
    a = Base(**MODEL_CFG).eval()
    torch.manual_seed(0)
    b = Amp(n_amp=8, **MODEL_CFG).eval()
    x = torch.randn(5, 256, 8)
    z = torch.randn(5, 8) * 3
    with torch.no_grad():
        assert torch.allclose(a(x), b(x, z), atol=1e-6)
    na = sum(p.numel() for p in a.parameters())
    nb = sum(p.numel() for p in b.parameters())
    assert na == 9492 and nb - na == 128


def test_amplitude_input_reaches_logits_after_update():
    _, Amp = build_models()
    torch.manual_seed(0)
    b = Amp(n_amp=8, **MODEL_CFG)
    opt = torch.optim.SGD(b.parameters(), lr=0.1)
    x, z, y = torch.randn(8, 256, 8), torch.randn(8, 8), torch.randint(0, 4, (8,))
    torch.nn.functional.cross_entropy(b(x, z), y).backward()
    assert b.classifier[1].weight.grad[:, 32:].abs().sum() > 0
    opt.step()
    b.eval()
    with torch.no_grad():
        assert not torch.allclose(b(x, z), b(x, z + 1.0))


def test_tokens_gain_invariant_and_log_sigma_shift():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((3, 1024, 8)) * rng.uniform(0.01, 5, 8)).astype(np.float32)
    t = tokens_from_raw(w)
    t2 = tokens_from_raw((w * np.float32(1.7)).astype(np.float32))
    assert np.max(np.abs(t - t2)) < 1e-5
    s = w.std(axis=1)
    np.testing.assert_allclose(amp_feature(s * 1.7, "log") - amp_feature(s, "log"),
                               np.log(1.7), atol=1e-6)


def test_standardizer_uses_given_rows_only():
    f = np.array([[1.0, 5.0], [3.0, 5.0]])
    mu, sd = fit_standardizer(f)
    np.testing.assert_allclose(mu, [2.0, 5.0])
    np.testing.assert_allclose(sd, [1.0, 1.0])  # zero-variance column guarded to 1


def test_safety_metrics_match_project_definition():
    cm = np.array([[80, 10, 5, 5], [2, 90, 5, 3], [1, 4, 95, 0], [3, 2, 1, 94]])
    m = metrics_from_cm(cm)
    ref = fault_vs_normal_summary(cm)
    assert abs(m["false_alarm_rate"] - ref["false_alarm_rate"]) < 1e-12
    assert abs(m["fault_recall"] - ref["fault_recall"]) < 1e-12
    assert abs(m["normal_recall"] - 0.8) < 1e-12


def test_paired_bootstrap_is_zero_for_identical_predictions():
    y = np.repeat([0, 1, 2, 3], 10)
    fid = np.repeat(np.arange(8), 5)
    pred = (y + (fid % 3 == 0)) % 4
    cm = per_file_cm(pred, y, fid, 8)
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    d = boot_diff(cm, cm, boot_indices(labels, n=50))
    assert all(v["point"] == 0 and v["ci"] == [0.0, 0.0] for v in d.values())


def test_op_counts():
    a, b = op_counts(0), op_counts(8)
    assert b["mac_total"] - a["mac_total"] == 128
    assert a["mac"]["scores"] == 256 * 256 * 32
