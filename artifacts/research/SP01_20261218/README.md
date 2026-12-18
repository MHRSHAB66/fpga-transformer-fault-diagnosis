# SP01 — post-aggregation frequency analysis (2026-12-18)

This folder holds the results of SP01, an analysis of what the deployed 4:1 token
aggregation does to the MAFAULDA spectrum. Train and validation splits only; the test
split was not loaded. No model, scale, golden vector or HLS file was changed, and no model
was trained.

- **Report:** `docs/reports/aggregation_spectral_analysis_20261218.md`
- **Persian summary:** `docs/reports/aggregation_spectral_analysis_fa_20261218.md`
- **Script:** `tools/research/sp01_aggregation_spectrum.py`
- **Data-free tests:** `tests/test_sp01_aggregation_theory.py`
- **Ledger:** `docs/research/experiment_ledger.json`, entry `SP01`

| File | Content |
|---|---|
| `theory.json`, `theory_curves.npz` | analytic response, alias map, synthetic float and INT10 validation, theory checks |
| `results.json` | every measured statistic: coverage, retention, alias fractions, 22–23 kHz band, 22 kHz line (coherence, physical RMS), INT10 SQNR, saturation, bias, η² summaries, AUCs, probe |
| `sanity_checks.json` | 26 pass/fail checks (all pass) plus diagnostics |
| `experiment_config.json` | constants, filter design, seeds, git HEAD, SHA-256 of protected files, library versions |
| `*.csv` | retention, alias fraction, band energy, SQNR and probe tables |
| `class_mean_spectra.npz` | class-mean PSDs for every variant and split, plus η² spectra |
| `figures/fig01…fig10` | response and alias map, PSDs, variant comparison, retention, alias share, η², probe, INT10 error, coherence |

**Variants:**

| Variant | What it is |
|---|---|
| A | raw signal |
| B | per-window z-score |
| C | float mean-of-4 (training path) |
| D | deployed raw-core INT10 path |
| Di | host-ingress INT10 path |
| E | plain `[::4]` decimation |
| F | 80 dB anti-aliasing FIR followed by `[::4]` |

The per-file cache (`D:/fpga_cache/sp01`, 334 MB) is not versioned. Rebuild it with the
`extract` commands given in the report.
