# SP02 — amplitude-aware Transformer (2026-12-18)

This folder holds the results of SP02, which tested giving the Transformer the 8
per-channel window σ values as a standardized log feature. Experiments ran on Kaggle,
train and validation splits only, one seed. The test split was not loaded. Nothing
deployed was modified.

- **Report:** `docs/reports/amplitude_aware_transformer_20261218.md`
- **Persian summary:** `docs/reports/amplitude_aware_transformer_fa_20261218.md`
- **Code:** `tools/research/sp02_amplitude.py`
- **Kaggle kernels:** `kaggle/sp02_amplitude/`
- **Tests:** `tests/test_sp02_amplitude.py`
- **Ledger:** `docs/research/experiment_ledger.json`, entry `SP02`

| Path | Content |
|---|---|
| `stage1/stage1_results.json` | probe metrics, bootstrap CIs, paired differences, per-file Normal results, channel AUCs |
| `stage1/stage1_val_predictions.npz` | per-window validation predictions of every probe |
| `stage1/stage1_sigma.npz` | per-window σ for train and validation (11 MB, not versioned) |
| `stage2/A_control/`, `stage2/B_amplitude/` | `best.pt` checkpoint and `history.json` training curve |
| `stage2/amp_standardizer.json` | log-σ mean and standard deviation, fitted on train windows |
| `stage2/stage2_results.json` | metrics, CIs, paired B − A, per-file results, gain study, op counts |
| `stage2/stage2_val_logits.npz` | validation logits for A and B, σ and z |
| `*.csv` | stage 1 probes, stage 2 metrics, per-file results, gain study |
| `figures/fig01…fig07` | stage 1 probes, σ per class, training curves, confusion matrices, paired differences, per-file results, gain robustness |
| `sanity_checks.json` | 22 checks, all passing |
| `kaggle_logs/` | Kaggle logs: stage 1 v1 (failed), stage 1 v2, stage 2 v1 |
