# SP03: Transformer necessity, robustness and efficiency benchmark (2026-12-18 to 2026-12-19)

This folder holds the results of SP03, which compares the Transformer family with a CNN, an
MLP, logistic regression and GBDT. Experiments ran on Kaggle. The test split was never
loaded. Nothing deployed was changed.

- **Report:** `docs/reports/model_comparison_benchmark_20261219.md`
- **Persian summary:** `docs/reports/model_comparison_benchmark_fa_20261219.md`
- **Code:** `tools/research/sp03_benchmark.py`, `sp03_report.py`, `sp03_final_test.py` (prepared, not run)
- **Kaggle kernels:** `kaggle/sp03/`
- **Tests:** `tests/test_sp03_benchmark.py`
- **Ledger:** entry `SP03`

| Path | Content |
|---|---|
| `runs/<kernel>/<job>/` | `result.json` (metrics; noise, gain and combined scenarios), `preds.npz` (validation and held-out predictions with labels and file ids), `history.json`, and `best.pt` for neural models |
| `runs/<kernel>/` | `run_summary.json`, worker logs, the job lists, and `cache_meta.json` (file list with label, split, condition and speed) |
| `kaggle_logs/` | Kaggle logs for every kernel |
| `analysis/` | `summary.json`, `sanity_checks.json` (all pass), CSV tables E1–E6, and `figures/fig01…fig10` |
| `final_test_protocol_DRAFT.json` | proposed frozen models with checkpoint SHA-256; **draft, not approved, not run** |

The R2 kernel completed only 7 of its 13 jobs: two workers ran out of GPU memory while
loading data, so 6 jobs never started. Those 6 were re-run unchanged in R2b and R2c.

The 12 GB Kaggle cache (`fpga-fault-sp03-cache` output) is not versioned here.
