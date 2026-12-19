"""Checks of the SP03 benchmark contracts (no MAFAULDA CSV is read)."""
import numpy as np
import torch

from tools.research.sp03_benchmark import (
    AMP_FAMILIES, GRS_SCENARIOS, LOGU_RATIOS, NOISE_SEED, _tokens_from_z, amp_input,
    amp_stats, build_model, gain_scenarios, gen_assign, jobset,
    subset_files)


def test_z_domain_noise_equals_v4_raw_domain_noise():
    """V4: raw x + N(0, var_c / 10^(SNR/10)) before z-score == zscore(z + k eps)."""
    rng = np.random.default_rng(0)
    raw = (rng.standard_normal((3, 1024, 8)) * rng.uniform(0.1, 9, 8) + rng.uniform(-4, 4, 8))
    mu, sd = raw.mean(1, keepdims=True), raw.std(1, keepdims=True)
    z = (raw - mu) / sd
    eps = np.random.default_rng([NOISE_SEED, 5]).standard_normal(raw.shape)
    for snr in (20, 0, -5):
        k = 10 ** (-snr / 20)
        raw_noisy = raw + eps * np.sqrt(raw.var(axis=1, keepdims=True) / 10 ** (snr / 10))
        t_raw = _tokens_from_z(((raw_noisy - raw_noisy.mean(1, keepdims=True))
                                / raw_noisy.std(1, keepdims=True)))
        t_z = _tokens_from_z(z + k * eps)
        assert np.max(np.abs(t_raw - t_z)) < 1e-4
        np.testing.assert_allclose(raw_noisy.std(1), sd[:, 0] * (z + k * eps).std(1), rtol=1e-10)


def test_generalization_split_matches_generalization_study_on_pool():
    from tools.generalization_study import file_split
    from src.config import DATA_RAW_DIR, LABEL_MAP
    from src.data.load_data import build_file_index
    from src.data.make_dataloaders import split_file_index
    from pathlib import Path
    idx = build_file_index(Path(DATA_RAW_DIR))
    idx = idx[idx["label"].isin(LABEL_MAP.keys())].reset_index(drop=True)
    tr, va, _ = split_file_index(idx)
    pool = set(map(str, tr["filepath"])) | set(map(str, va["filepath"]))
    parts = [Path(p).parts for p in idx["filepath"]]
    cond = np.array(["/".join(pp[pp.index("mafaulda") + 1:-1]) for pp in parts])
    speed = np.array([float(Path(p).stem) for p in idx["filepath"]])
    meta = {"file_cond": cond, "file_speed": speed,
            "file_label": np.array([LABEL_MAP[l] for l in idx["label"]])}
    inpool = np.array([str(p) in pool for p in idx["filepath"]])
    assert inpool.sum() == 1560
    for name in ("sev_mid", "sev_max_nmid", "speed_mid"):
        ref = file_split(name, meta)
        got = gen_assign(name, cond[inpool], speed[inpool])
        assert list(ref[inpool]) == list(got)
        for t in ("train", "val", "test"):           # every class present in every part
            assert len(set(meta["file_label"][inpool][got == t])) == 4, (name, t)


def test_subsets_nested_and_cover_every_class():
    labels = np.repeat([0, 1, 2, 3], [34, 233, 349, 749])
    for seed in (42, 1, 2):
        prev = set()
        for frac in (0.05, 0.1, 0.25, 0.5):
            s = set(subset_files(labels, frac, seed).tolist())
            assert prev <= s
            assert all(np.sum(labels[list(s)] == k) >= 2 for k in range(4))
            prev = s


def test_gain_scenarios_bounds_and_count():
    sc = gain_scenarios()
    assert len(sc) == 9 + len(LOGU_RATIOS) * 10 + 16 + 4
    for name, kind, g in sc:
        if kind.startswith("logu_r"):
            r = float(kind[6:])
            assert np.all(g >= 1 / r - 1e-12) and np.all(g <= r + 1e-12)
    names = {n for n, _, _ in sc}
    assert set(GRS_SCENARIOS) <= names


def test_relative_features_invariant_to_common_gain_only():
    ls = torch.randn(16, 8)
    st = amp_stats("T3c", ls.numpy().astype(np.float64))
    st_t = (torch.tensor(st[0], dtype=torch.float32), torch.tensor(st[1], dtype=torch.float32))
    a = amp_input("T3c", ls, st_t, torch)
    b = amp_input("T3c", ls + np.log(1.7), st_t, torch)
    assert torch.allclose(a, b, atol=1e-5)
    g = torch.tensor(np.log([1, 1.3, 1, 1, 0.7, 1, 1, 1]), dtype=torch.float32)
    assert not torch.allclose(a, amp_input("T3c", ls + g, st_t, torch))


def test_model_sizes_and_jobsets():
    sizes = {f: sum(p.numel() for p in build_model(f).parameters()) for f in
             ("T1", "T2", "T3c", "N1", "N2")}
    assert sizes == {"T1": 9492, "T2": 9620, "T3c": 9620, "N1": 8948, "N2": 10269}
    assert AMP_FAMILIES == {"T2", "T3a", "T3b", "T3c"}
    for name in ("r1", "r2", "r3a", "r3b", "classical"):
        ids = [j["id"] for j in jobset(name)]
        assert len(ids) == len(set(ids))
