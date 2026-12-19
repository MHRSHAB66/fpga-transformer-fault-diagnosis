# SP03 — Is the Transformer necessary? Robustness, generalization, data and hardware cost on MAFAULDA

**Date:** 2026-12-19 · **Experiment ID:** SP03 · **Branch:** `research/sp03-model-comparison`
(built on `research/sp02-amplitude-aware`)

**Status:** software-measured. Validation and held-out groups only; **the original test split
was never loaded.** The final test script is prepared but **not executed**, pending approval of
the frozen protocol (§11).

| | |
|---|---|
| Code | `tools/research/sp03_benchmark.py` (Kaggle), `tools/research/sp03_report.py` (local), `tools/research/sp03_final_test.py` (prepared) |
| Kaggle kernels | `kaggle/sp03/` |
| Tests | `tests/test_sp03_benchmark.py` (6 pass) |
| Results | `artifacts/research/SP03_20261218/` (`runs/<kernel>/<job>/` with result, predictions, history and checkpoint; `analysis/` with tables, figures, `summary.json` and `sanity_checks.json`) |

Nothing deployed was modified: weights, HLS sources, quantization constants, golden vectors,
bitstreams, the presentation, and the SP01/SP02 evidence are all unchanged.

---

## 0. Answers to the research questions

All numbers are validation balanced accuracy unless stated otherwise. "3 seeds" means
mean ± sd over seeds 42, 1 and 2. CIs are 95% stratified file bootstraps for a single
checkpoint; they do not measure seed variance.

1. **Is the Transformer necessary for high clean accuracy? No.** Two simpler model types
   match or beat it:

   | Model | Balanced accuracy (3 seeds) |
   |---|---|
   | N1 1D CNN (8,948 params, 0.88 M MAC/window) | **99.99 ± 0.01%** |
   | GBDT on spectral features | 99.97 ± 0.00% |
   | GBDT on spectral + amplitude features | 99.98 ± 0.01% |
   | Logistic regression (LR) on spectral + amplitude features (deterministic, 1 run) | 99.93% |
   | T1, the baseline Transformer (9,492 params, 6.36 M MAC) | **98.15 ± 0.39%** |

   Paired against T1 (seed 42): CNN +1.98 pp [+0.97, +3.51]; GBDT-spec +1.98 pp
   [+0.95, +3.55]; LR-spec_amp +1.94 pp [+0.92, +3.51]. Only the amplitude-aware Transformer
   T2 comes close (99.76 ± 0.09%).

2. **Does it outperform simpler methods under noise? No, not when the comparison is
   matched.** With identical noise-augmented training, at 0 dB:

   | Model | 0 dB |
   |---|---|
   | GBDT-spec_amp | 96.9% |
   | CNN | 96.4% |
   | LR-spec_amp | 94.0% |
   | T3b | 92.9% |
   | T1 | **85.4%** |

   Trained on clean data only, the amplitude-aware Transformers degrade most gracefully
   (T3a 90.5%, T3c 81.8%, T2 80.1% at 0 dB, seed 42). T1 (61.9 ± 1.0%) and the CNN
   (53.1 ± 6.2%) are no better than GBDT (36–54%). That advantage comes from the amplitude
   input, not from attention: T1 has none.

3. **Does it generalize better to unseen severity or speed? The baseline does not.** T1 is
   the worst model on unseen highest severity (77.7%; others 85.1–92.6%) and on the unseen
   37–47 Hz band (96.0%; others 98.0–99.9%). On unseen middle severity, T1 (93.0%) and T3b
   (92.2%) are both far below every other model (99.2–99.98%). All seed 42. In the hardest split, unseen highest severity, the
   amplitude-aware Transformers reach the highest accuracy (T3b 94.9%, T2 94.4%) and
   macro-F1 (0.90 vs 0.82–0.88). Their balanced accuracy (92.5–92.6%) ties with LR, GBDT-spec
   and the CNN (91.1–92.4%; overlapping CIs). This is a single seed and not conclusive.

4. **Better sensor-gain robustness? Not because of the architecture.**
   - T1, the CNN and the spectral-only classical models see only z-scored tokens, so they are
     gain-invariant by construction; that is a property of the input normalization.
   - Adding amplitude makes any model gain-sensitive. Under the pre-declared robustness score
     (GRS, §6), T2 scores 0.961 ± 0.001 with a worst case of 68.7%.
   - Per-channel gain augmentation (T3b) restores robustness (GRS 0.992 ± 0.002, worst
     94.3%). LR on spectral + amplitude features is even more robust (GRS 0.999, worst
     98.5%).

5. **More or less training data? More.**

   | Training data | T1 (3 seeds) | CNN | LR-spec_amp | GBDT-spec |
   |---|---|---|---|---|
   | 5% of files (68 files) | 73.6 ± 1.6% | 90.7 ± 3.5% | 94.6 ± 4.7% | 87.8 ± 6.3% |
   | 25% | 89.6 ± 6.6% | 99.6 ± 0.5% | 98.9% | 97.6% |

   T1 needs at least 50% of the files to approach its full-data accuracy. It is the least
   data-efficient model tested.

6. **Do amplitude features help generalization or exploit dataset patterns? Both.**
   - For the Transformer they help everywhere: clean +1.6 pp (3 seeds), unseen highest
     severity 77.7% → 92.5%, and noise.
   - For GBDT, adding amplitude **hurts** extrapolation to unseen highest severity
     (91.5% → 85.1%; imbalance recall 77% → 41%). This is consistent with trees treating
     absolute level as a dataset-specific cue.
   - Amplitude alone separates classes well (GBDT 96.6%), but it fails under any calibration
     change (worst 46.9%).

7. **Can gain augmentation keep the SP02 gains? Mostly.**
   - T3b (independent per-channel gains, log-uniform in [1/1.5, 1.5]) gives up 0.4 pp of
     clean accuracy (99.34 ± 0.15% vs T2 99.76 ± 0.09%).
   - It raises the worst gain case from 68.7% to 94.3% and keeps Normal recall at
     98.85 ± 0.57%.
   - Common-gain augmentation (T3a) and relative features (T3c) only remove the common-gain
     failure; per-channel errors still cut them to 72% and 63%.

8. **Is the Transformer computationally justified? Not on this evidence.**
   - T1 needs about 7× the MACs of the CNN and about 250× the arithmetic of the FFT + LR
     pipeline. It also needs exp (262k per window), LayerNorm and GELU.
   - Its accuracy, data efficiency and matched-noise robustness are all lower than the CNN's.
   - Its one real advantage is that **it is built, bit-exact and measured on the board**
     (14.95 ms per window, worst 16.56 ms over 100,000 windows, 210/220 DSP). None of the
     alternatives has hardware evidence yet.

9. **Strongest alternative for FPGA deployment: the 1D CNN (N1).** It has:
   - the best or tied-best clean accuracy over 3 seeds, and 96.4% at 0 dB with noise
     training;
   - gain invariance (no amplitude input) and the best data efficiency among neural models;
   - 0.88 M MAC per window, ReLU only, BatchNorm that folds into the convolutions, and about
     12 k intermediate values (analytic).

   The runner-up is FFT + LR. It has a tiny classifier, but needs an FFT/log front end, and
   with clean training it fails by **missing faults** under noise (fault recall 37–40% at 0 dB).
   GBDT needs about 290 KB of tree storage (400 trees, 24,400 nodes).

10. **Defensible contributions:**
    1. The complete, board-validated integer Transformer system (on-chip preprocessing,
       bit-exact, hard real-time at the board boundary). This is an engineering result that
       SP03 does not change.
    2. An honest, leakage-controlled benchmark showing that **on MAFAULDA the architecture
       matters less than the input representation and training choices** (amplitude, noise
       augmentation). A small CNN or a spectral linear model is a better accuracy/cost point
       than the Transformer. This is a negative result for the Transformer, and it is
       publishable.
    3. The SP01 aliasing and common-mode-line analysis.
    4. The amplitude/gain-robustness trade-off and its per-channel-augmentation fix
       (SP02/SP03).
    5. The demonstration that the random file split saturates: several models reach 99.9%+,
       so unseen-severity holdouts are needed.

11. **Further experiments needed before publication.** See §12: the locked test evaluation,
    multi-seed E4 and noise studies, the CNN on FPGA (quantized, measured), real or
    cross-machine data, power measurement, and architecture fairness (a small search for
    every family, not only the deployed Transformer configuration).

**Plain statement:** under clean in-distribution conditions, with limited data, and under
matched noise augmentation, simpler models (the 1D CNN and spectral GBDT/LR) consistently
outperform the baseline Transformer. The Transformer's measured value in this project lies
in the completed, verified FPGA implementation, not in classification performance.

## 1. Design

**Data contract (shared by every model).**
- MAFAULDA, all 8 channels, 1,024-sample windows, stride 1,024, per-window per-channel
  z-score, 4:1 aggregation, SEQ=256.
- The unchanged file-level split: train 1,365 files / 333,060 windows; validation 195 /
  47,580 (Normal: 34 / 5 files). The 391 test files were listed only to assert they are
  excluded, and were never read.
- One Kaggle CPU kernel built a cache of the 1,560 train+validation files once (688 s):
  exact float32 tokens, float16 z-scored 1,024-sample windows, per-window σ, the SP01 spectral
  features, and noisy validation copies.
- All models read this cache. Feature standardization (for LR, and for the amplitude inputs)
  is fitted on training windows only.

**Model families.**

| ID | Model | Params | Input |
|---|---|---|---|
| T1 | deployed SEQ=256 Transformer (d=32, 4 heads, FFN 64, 1 layer) | 9,492 | tokens |
| T2 | T1 + 8 standardized ln σ concatenated to the pooled vector (SP02) | 9,620 | tokens + ln σ |
| T3a | T2 + random **common** gain augmentation, ln g ~ U(±ln 2) | 9,620 | as T2 |
| T3b | T2 + random **independent per-channel** gains, ln g_c ~ U(±ln 1.5) | 9,620 | as T2 |
| T3c | T2 with **relative** features ln σ_c − mean_c ln σ_c (invariant to a common gain only) | 9,620 | as T2 |
| N1 | 1D CNN: conv(8→16, k7) → conv(16→32, k5, s2) → conv(32→32, k5, s2), each BN+ReLU, then global average pool → Linear(32, 4) | 8,948 | tokens |
| N2 | MLP on flattened tokens: 2048 → 5 (ReLU) → 4 | 10,269 | tokens |
| LR | StandardScaler + logistic regression (C=1, balanced classes) | 548–580 coefficients | features |
| GBDT | HistGradientBoosting (balanced classes) | 400 trees, 24,400 nodes | features |

Classical feature sets: `amp` = 8 × ln σ; `spec` = SP01 "C" features (16 log band energies over
0–6.25 kHz + log mean square, per channel; 136 values); `spec_amp` = both.

The CNN was designed once, without tuning. Its choices:
- small kernels, with stride for downsampling;
- BatchNorm, which folds into the convolution weights for integer hardware;
- ReLU only, and global average pooling as in the Transformer;
- a parameter budget close to T1's.

The MLP is position-sensitive by design (flattened input) and serves only as a lower bound.

**Training (all neural models, identical).**
- Adam 1e-3, batch 64, class-weighted cross-entropy n/(4·n_k).
- At most **60 epochs, patience 12**. This is the longer budget, because SP02's control was
  still improving at 30.
- The checkpoint is the epoch with the best validation macro-F1.
- The seed sets initialization and batch order.
- The data stays resident on the GPU, with 2 worker processes per T4.

Classical models use fixed hyperparameters with no validation-based selection. They are
trained on **all** training windows; SP02 used every 8th window. Neural models therefore get a
selection advantage on validation that classical models do not.

**Staging.**

| Stage | Jobs |
|---|---|
| R1 | seed-42 screening: T1, T2, T3a, T3b, T3c, N1, N2, plus re-evaluation of the SP02 checkpoints |
| T3 selection | the pre-declared rule (highest gain-robust score, §6) chose **T3b** for all later rounds |
| R2 / R2b / R2c | seeds 1 and 2 for T1, T2, T3b, N1, N2; matched noise-augmented training for T1, T3b and N1 |
| R3a | E4 generalization holdouts |
| R3b | E5 data efficiency |
| Classical | 68 jobs covering E1–E5 and E7 |

**Noise (E2).** The V4 definition from `tools/robustness_cmodel.perturb`: white Gaussian
noise per window and channel, with variance equal to the window's AC power / 10^(SNR/10),
added before the z-score. Because the z-score is affine-invariant, this is exactly
zscore(z + 10^(−SNR/20)·ε) on the z-scored window (unit test: tokens agree to < 1e-4). ε comes
from `default_rng([20261218, window])`, is identical for every model, and is shared across
SNR levels (common random numbers).

Noise-augmented training uses the same recipe for neural and classical models: with
p = 0.5 per window, SNR ~ U(0, 30) dB, applied before re-normalization (as in the existing
`random_noise` study). The neural noise runs re-normalize on the GPU from the float16 z
windows.

**Gain (E3).** A gain applied before preprocessing leaves the tokens unchanged and multiplies
σ by g. The scenario set has 69 entries:
- 9 common gains, 0.5 to 2.0;
- per-channel gains drawn **log-uniform in [1/r, r]** for r = 1.1, 1.25, 1.5 and 2.0, 10
  fixed draws each;
- 16 single-channel ×0.5 / ×2 cases;
- 4 calibration scenarios: b1 sensor ×1.2, b2 sensor ×0.8, microphone preamp ×0.5, all
  accelerometers ×2.

**Terminology correction for SP02.** Its "±s" spreads were log-uniform in [1/(1+s), 1+s],
for example [0.667, 1.5] for s = 0.5, not [1−s, 1+s]. SP02's numbers are unaffected; only the
label was imprecise.

**Generalization (E4).** The hold-out rules are those of `tools/generalization_study.py`,
applied only to the 1,560 train+validation files. A unit test confirms identical assignments
on that pool, and that every part contains all four classes. The original test files are
excluded, so groups are smaller than in the 2026-11-10 study.
- Each split holds out a "test" level (reported) and a different "val" level (used for
  checkpoint selection).
- Normal files have no severity; the 37–47 Hz Normal files are held out, and 22–27 Hz is
  used for selection.

| Split | Train files | Held-out windows |
|---|---|---|
| sev_mid (unseen middle severity) | 877 | 80,032 |
| sev_max_nmid (unseen highest severity) | 937 | 70,760 |
| speed_mid (unseen 37–47 Hz band) | 1,082 | 78,812 |

**Data efficiency (E5).** Nested, class-stratified file subsets of 5, 10, 25 and 50% (at
least 2 files per class), with three subset seeds for 5–25%. Validation is fixed.

## 2. Execution and provenance

| Kaggle kernel (private) | Version | Hardware | Wall time | Jobs |
|---|---|---|---|---|
| `fpga-fault-sp03-cache` | v1 | CPU (4 cores) | 688 s (cache build) | — |
| `fpga-fault-sp03-gpu-r1` | v1 | 2 × T4 | 7,913 s | 9 / 9 |
| `fpga-fault-sp03-classical` | v1 | CPU | 2,921 s | 68 / 68 |
| `fpga-fault-sp03-gpu-r3b` | v1 | 2 × T4 | 4,101 s | 24 / 24 |
| `fpga-fault-sp03-gpu-r2` | v1 | 2 × T4 | 5,493 s | 7 / 13 |
| `fpga-fault-sp03-gpu-r3a` | v1 | 2 × T4 | 6,116 s | 12 / 12 |
| `fpga-fault-sp03-gpu-r2b` | v1 | 2 × T4 (1 worker/GPU) | 2,330 s | 3 / 3 |
| `fpga-fault-sp03-gpu-r2c` | v1 | 2 × T4 | 3,590 s | 3 / 3 |

**The R2 failure.** In R2, the two worker processes that had to load the float16 noise windows
(8.5 GB) ran out of GPU memory, because each shared a T4 with a training worker that used
about 5.9 GB. Their 6 jobs never started. They were re-run **unchanged** (byte-identical
embedded code) as R2b, with one worker per GPU, and R2c. All 126 jobs completed.

**GPU budget.** About 8.2 GPU-session hours in total.

**Source integrity.** Every kernel asserts by SHA-256 that the attached `fpga-fault-src` core
modules match the repository.

**Sanity checks** (`analysis/sanity_checks.json`, all pass):
- Re-evaluating the SP02 checkpoints in the new pipeline reproduces SP02 (A: |Δacc| = 4·10⁻⁶,
  one window in 47,580; B: identical).
- The cache contains only train and validation files: 1,365 + 195, with no debug limits.
- Every selection metric recomputes exactly from the stored predictions.
- No job failed.
- The unit tests prove the noise equivalence and the split equality.

**Timing caveat.** Training times were measured with two jobs sharing each GPU, except R2b.
Use them for relative order of magnitude only.

## 3. E1 — clean classification (validation)

`analysis/E1_clean.csv`, `fig01`, `fig09`

| Model | Seeds | Balanced acc. (mean ± sd) | Seed-42 balanced acc. [file CI] | Normal recall (mean) | False alarms (mean) | Fault recall (mean) |
|---|---|---|---|---|---|---|
| N1 CNN | 3 | **99.99 ± 0.01** | 99.98 [99.94, 100] | 99.97 | 0.03 | 100.00 |
| GBDT-spec_amp | 3 | 99.98 ± 0.01 | 99.97 [99.92, 100] | 99.97 | 0.03 | 100.00 |
| GBDT-spec | 3 | 99.97 ± 0.00 | 99.97 [99.93, 100] | 100.00 | 0.00 | 99.98 |
| LR-spec_amp | 1 (deterministic) | 99.93 | 99.93 [99.89, 99.97] | 100.00 | 0.00 | 99.98 |
| T3a | 1 | 99.80 | 99.80 [99.59, 99.94] | 99.92 | 0.08 | 99.97 |
| T2 | 3 | 99.76 ± 0.09 | 99.86 [99.72, 99.95] | 99.75 | 0.25 | 99.98 |
| T3c | 1 | 99.73 | 99.73 [99.48, 99.91] | 99.43 | 0.57 | 99.98 |
| LR-spec | 1 | 99.73 | 99.73 [99.60, 99.84] | 99.59 | 0.41 | 99.92 |
| T2, SP02 checkpoint (30 epochs) | 1 | 99.37 | [98.72, 99.84] | 98.69 | 1.31 | 99.99 |
| T3b | 3 | 99.34 ± 0.15 | 99.21 [98.85, 99.53] | 98.85 | 1.15 | 99.83 |
| **T1** | 3 | **98.15 ± 0.39** | 98.00 [96.43, 99.02] | 95.52 | 4.48 | 99.73 |
| T1, SP02 checkpoint (30 epochs) | 1 | 98.00 | [97.49, 98.49] | 95.98 | 4.02 | 99.53 |
| GBDT-amp | 3 | 96.62 ± 0.04 | 96.61 | 99.86 | 0.14 | 99.71 |
| LR-amp | 1 | 84.94 | 84.94 | 92.95 | 7.05 | 94.69 |
| N2 MLP | 3 | 63.24 ± 2.03 | 65.25 | 24.23 | 75.77 | 93.63 |

**Observations.**
- **The longer budget does not help T1.** At 60 epochs and seed 42 it reaches 98.00%, the
  same as the 30-epoch SP02 checkpoint (best epochs 38/29/36 across seeds).
- **Normal validation files (seed 42).** T1: 99.6 / 97.5 / 96.7 / **83.6** / 99.2%. The CNN
  and GBDT-spec reach 99.6–100% on all five; T2 reaches 100% on all five.
- **Worst files.** T1's worst files are bearing faults: `underhang/cage_fault/20g/13.312`
  70.9%, `outer_race/35g/28.672` 73.4%. The CNN's worst file is at 99.6%.
- **The split saturates.** Several models reach 99.9%+. The random file split cannot separate
  the strong models, which is why E2–E5 matter.

## 4. E2 — noise robustness

`analysis/E2_noise.csv`, `fig02`

**Clean-trained models.** Balanced accuracy, seed 42 (the 0 dB column also shows the
3-seed mean ± sd where available):

| Model | 30 dB | 20 dB | 10 dB | 5 dB | 0 dB (3 seeds) | −5 dB |
|---|---|---|---|---|---|---|
| T1 | 98.0 | 97.8 | 93.3 | 75.9 | 61.3 (61.9 ± 1.0) | 41.6 |
| T2 | 99.8 | 99.8 | 99.7 | 97.6 | 80.1 (77.4 ± 5.0) | 67.3 |
| T3a | 99.8 | 99.8 | 99.8 | 99.3 | **90.5** | 69.9 |
| T3b | 99.2 | 99.1 | 97.6 | 85.0 | 70.3 (69.9 ± 0.9) | 61.5 |
| T3c | 99.7 | 99.7 | 99.3 | 97.4 | 81.8 | 56.9 |
| N1 CNN | 100.0 | 100.0 | 99.4 | 91.7 | 60.3 (53.1 ± 6.2) | 42.1 |
| LR-spec | 99.5 | 98.5 | 53.6 | 46.2 | 38.6 | 32.0 |
| LR-spec_amp | 99.9 | 99.8 | 63.7 | 47.4 | 40.6 | 31.9 |
| GBDT-spec | 99.9 | 99.6 | 94.5 | 75.3 | 33.9 (36.1 ± 2.0) | 25.4 |
| GBDT-spec_amp | 100.0 | 98.9 | 96.4 | 86.4 | 53.6 (53.5 ± 0.3) | 44.3 |

**Matched noise-augmented training** (p = 0.5, SNR U[0, 30] dB; seed 42):

| Model | Clean | 10 dB | 5 dB | 0 dB | −5 dB | 0 dB Normal recall / false alarms / fault recall |
|---|---|---|---|---|---|---|
| GBDT-spec_amp + noise | 99.98 | 100.0 | 99.8 | **96.9** | 73.5 | 92.2 / 7.8 / 99.9 |
| N1 CNN + noise | 99.99 | 99.9 | 99.7 | **96.4** | **78.7** | 97.4 / 2.6 / 99.3 |
| LR-spec_amp + noise | 99.80 | 99.4 | 98.7 | 94.0 | 77.4 | 85.2 / 14.8 / 99.5 |
| T3b + noise | 99.38 | 99.4 | 98.9 | 92.9 | 78.5 | 78.9 / 21.1 / 99.5 |
| GBDT-spec + noise | 99.9 | 99.1 | 97.4 | 88.4 | 60.9 | 72.0 / 28.0 / 99.6 |
| LR-spec + noise | 99.5 | 97.9 | 95.2 | 86.5 | 65.7 | 94.3 / 5.7 / 96.4 |
| T1 + noise | 97.97 | 97.4 | 95.2 | **85.4** | 68.5 | 62.2 / 37.8 / 99.1 |

**Failure modes differ, and balanced accuracy hides it.** At 0 dB, the clean-trained
Transformers, the CNN and GBDT turn Normal windows into **false alarms** (T1: Normal recall
0.2%, false alarms 99.8%). Clean-trained LR does the opposite: it calls almost everything
Normal, so faults are **missed** (fault recall 37–40%), which is the more dangerous error.
Noise augmentation fixes most of both.

**Worst case.** The worst balanced accuracy over all noise levels is highest for
CNN + noise and T3b + noise (78.7% and 78.5%), then LR-spec_amp + noise (77.4%).

**Caveat.** This is synthetic white Gaussian noise. It says nothing about real industrial
noise (impulsive, coloured, or narrow-band interference such as the SP01 22 kHz line).

## 5. E3 — sensor-gain robustness

`analysis/E3_gain.csv`, `fig03`

**Gain-invariant by construction** (their input is z-scored tokens or spectral features of
z-scored tokens): T1, N1, N2, LR-spec, GBDT-spec. SP02 verified this end to end (0 changed
predictions).

**Gain-robust score (GRS).** Pre-declared before any T3 result: the mean balanced accuracy
over common gains 0.8–1.25, 20 per-channel draws with r ≤ 1.25, and the 4 calibration
scenarios.

| Model | Nominal | GRS (3 seeds) | Worst of 69 scenarios | Common gain 0.5–2 (min) | Per-channel r = 2 (min) | Mic preamp ×0.5 | All accelerometers ×2 |
|---|---|---|---|---|---|---|---|
| T2 | 99.86 | 0.961 ± 0.001 | 68.7 (radial_b1 ×0.5) | 89.5 | 72.2 | 71.3 | 74.4 |
| T3a (common-gain augmentation) | 99.80 | 0.970 | 72.0 | **99.8** | 72.0 | 77.2 | 76.7 |
| **T3b (per-channel augmentation)** | 99.21 | **0.992 ± 0.002** | **94.3** | 95.5 | 94.3 | 98.9 | 94.9 |
| T3c (relative features) | 99.73 | 0.962 | 62.7 | **99.7** | 62.7 | 78.8 | 77.2 |
| T3b + noise | 99.38 | 0.992 | 92.2 | — | — | — | — |
| LR-spec_amp | 99.93 | **0.999** | **98.5** | 98.5 | 99.0 | 99.9 | 99.3 |
| GBDT-spec_amp | 99.97 | 0.997 ± 0.001 | 92.3 | 93.8 | 92.3 | 100 | 93.8 |
| GBDT-amp | 96.61 | 0.826 | 46.9 | 49.3 | 46.9 | 66.0 | 49.5 |
| LR-amp | 84.94 | 0.778 | 40.1 | 41.6 | 42.3 | 63.9 | 40.1 |

**Readings.**
- **T3a and T3c are invariant only to a common gain.** Relative features cancel a common gain
  exactly, but not independent per-channel gains.
- **T3b pays about 0.4 pp of clean accuracy for robustness.** Over 3 seeds, its nominal is
  99.34 ± 0.15% against T2's 99.76 ± 0.09%.
- **Spectral + amplitude LR is the most gain-robust amplitude-using model.** When spectral
  features are present, it relies only weakly on amplitude.

## 6. E4 — unseen severity and operating speed

`analysis/E4_generalization.csv`, `fig04`. Seed 42, one run per model. Balanced accuracy on the
held-out group [file-bootstrap CI].

| Model | Unseen middle severity | Unseen highest severity | Unseen 37–47 Hz |
|---|---|---|---|
| T1 | **92.96** [90.5, 95.1] | **77.71** [73.5, 81.5] | **96.01** [94.1, 97.4] |
| T2 | 99.19 | 92.52 [89.6, 95.2] | 99.48 |
| T3b | 92.21 | 92.57 [89.5, 95.5] | 98.03 |
| N1 CNN | 99.95 | 91.12 [89.3, 92.9] | 99.54 |
| LR-spec | 99.68 | 92.36 [89.9, 94.4] | 99.69 |
| LR-spec_amp | 99.87 | 91.54 | 99.88 |
| GBDT-spec | 99.73 | 91.55 [89.0, 94.0] | 99.81 |
| GBDT-spec_amp | **99.98** | 85.14 [81.5, 88.9] | **99.89** |

**Unseen highest severity, by class.** Accuracy / macro-F1 / recall
(Normal, Imbalance, Misalignment, Bearing):

| Model | Accuracy | Macro-F1 | N | I | M | B |
|---|---|---|---|---|---|---|
| T3b | 94.9% | 0.901 | 96.1 | 79.0 | 99.4 | 95.8 |
| T2 | 94.4% | 0.899 | 99.0 | 76.4 | 99.2 | 95.4 |
| GBDT-spec | 91.9% | 0.875 | 98.8 | 76.9 | 99.5 | 91.0 |
| N1 CNN | 83.6% | 0.822 | 99.9 | 91.4 | 98.5 | **74.7** |
| GBDT-spec_amp | 93.3% | 0.840 | 99.9 | **41.2** | 99.6 | 99.8 |
| T1 | 75.3% | 0.722 | 67.3 | 81.4 | 97.6 | 64.6 |

**Readings.**
- Every model extrapolates worse to unseen highest severity than it interpolates to unseen
  middle severity or speed.
- The baseline Transformer is the weakest on unseen highest severity and on the unseen speed
  band. On unseen middle severity it is second-weakest (93.0%), just ahead of T3b (92.2%);
  every other model there exceeds 99%.
- The amplitude-aware Transformers lead in accuracy and macro-F1 on the extrapolation split,
  but not in balanced accuracy, and only with one seed.
- **Different models fail on different classes.** The CNN loses bearing faults (74.7%).
  GBDT-spec_amp loses heavy imbalance (41.2%), consistent with absolute amplitude being used
  as a level cue that does not extrapolate.
- **T3b's unseen-middle-severity result (92.2%, Normal recall 78.9%)** is far below T2 there
  (99.2%). Per-channel gain augmentation may reduce the extra information amplitude gives for
  Normal when severity shifts. This is one seed, a hypothesis only.
- These are within-MAFAULDA generalization tests on one rig, **not** evidence of cross-machine
  generalization.

## 7. E5 — data efficiency

`analysis/E5_data_efficiency.csv`, `fig05`. Validation balanced accuracy; mean ± sd over
3 subset seeds at 5–25%, 1 seed at 50%, 3 seeds at 100% (1 for LR).

| Training files | 68 (5%) | 136 (10%) | 340 (25%) | 681 (50%) | 1,365 (100%) |
|---|---|---|---|---|---|
| LR-spec_amp | **94.6 ± 4.7** | 96.4 ± 2.0 | 98.9 ± 1.5 | 99.94 | 99.93 |
| LR-spec | 94.2 ± 5.0 | **96.6 ± 1.9** | 98.9 ± 1.0 | 99.65 | 99.73 |
| N1 CNN | 90.7 ± 3.5 | 95.1 ± 0.9 | **99.6 ± 0.5** | **99.995** | 99.99 |
| GBDT-spec | 87.8 ± 6.3 | 88.6 ± 5.3 | 97.6 ± 3.0 | 99.88 | 99.97 |
| GBDT-spec_amp | 83.9 ± 4.1 | 84.5 ± 4.2 | 95.8 ± 4.5 | 99.96 | 99.98 |
| T2 (1 seed) | 82.0 | 86.6 | 98.2 | 99.36 | 99.76 |
| **T1** | **73.6 ± 1.6** | 78.2 ± 2.2 | 89.6 ± 6.6 | 97.97 | 98.15 |

**Normal recall at 5%.** LR 81.7%, CNN 69.7%, T1 33.1% ± 8.0%. With few Normal files (2–3),
the Transformer almost never recognizes Normal.

**Training cost at full data** (Kaggle, shared GPU or CPU core): T1 4,705 s, T2 5,650 s,
CNN 1,273 s, LR-spec 21 s, GBDT-spec 241 s.

## 8. E6 — hardware efficiency

`analysis/E6_hardware.csv`, `fig06_07`, `fig08`

**Evidence classes.** Only T1 has **measured** FPGA results. Every other row is an
**analytic** operation count; the "est. ms" column is a naive bound and is **not** a
synthesis result.

| Model | Evidence | Params / storage | MAC per window | Other ops | Peak intermediates | Notes |
|---|---|---|---|---|---|---|
| T1 | **MEASURED** (V1 system) | 9,492 / 11.9 KB INT10 | 6,357,568 | exp 262,144; LayerNorm 16,416; GELU 16,400 | ~35 k values | 31,734 LUT, 30,921 FF, 70.5 BRAM36, **210/220 DSP**; core + DMA **14.95 ms**, worst **16.56 ms** / 100k windows; on-chip preprocessing adds 4,936 LUT (V2 − V1) |
| T2 / T3b | analytic | 9,620 / 12.0 KB | +128 | + 8 log₂ (64-entry LUT; reuses on-chip k, r) | ~35 k | needs re-quantization, new HLS and bitstream |
| **N1 CNN** | analytic | 8,948 / 11.2 KB | **884,864** (7.2× fewer) | ReLU 10,240; BN folded | 12,288 values; line buffers ~300 | regular conv dataflow; no exp/LN/GELU |
| N2 MLP | analytic | 10,269 | 10,260 | ReLU 5 | 2,053 | not competitive in accuracy |
| LR-spec(_amp) | analytic | 820–868 | ~25 k incl. FFT (8 × 256-pt real FFT, Hann, \|X\|², band sums) + 544–576 | log10 136 (+ log₂ 8) | ~4.1 k | FFT + log front end dominates; classifier trivial |
| GBDT-spec(_amp) | analytic | 400 trees, 24,400 nodes, ~293 KB at 12 B/node | ~25 k (FFT features) | ≤ 3,627–3,742 comparisons (sum of tree depths); depth ≤ 14 | ~4.1 k | ~65 BRAM36 for nodes; irregular branching |

**Deadline (20.48 ms).** Only T1 is proven on the board (14.95 ms; 16.56 ms worst case). On
operation counts, the CNN needs about 1/7 of T1's MACs and none of its nonlinear blocks, so a
CNN accelerator would plausibly meet the deadline with far fewer DSPs. That is an estimate; it
must be synthesized and measured before being claimed. The FFT + LR pipeline is lighter
still: about 25 k multiplies plus 136 logarithms.

All alternatives share the same z-score and aggregation front end (measured: 4,936 LUT
on chip).

## 9. E7 — combined disturbances (pre-declared, validation, seed 42)

| Model | 10 dB + common ×1.25 | 10 dB + mic ×0.5 | 5 dB + common ×0.8 | 5 dB + b1 sensor ×1.2 |
|---|---|---|---|---|
| N1 + noise | **99.9** | **99.9** | **99.7** | **99.7** |
| GBDT-spec_amp + noise | 99.8 | 99.9 | 99.4 | **99.7** |
| LR-spec_amp + noise | 99.3 | 99.4 | 98.4 | 98.4 |
| T3b + noise | 99.1 | 99.2 | 99.0 | 98.4 |
| T1 + noise | 97.4 | 97.4 | 95.2 | 95.2 |
| T2 (clean training) | 97.3 | **70.8** | 99.0 | 89.9 |

Gain-invariant models are unaffected by the gain part. The weak points are T2's microphone
calibration sensitivity and T1's lower base robustness. Unseen severity combined with noise
was **not run**.

## 10. Limitations

- **Seeds.** Multi-seed (3) results exist for E1 (T1, T2, T3b, N1, N2, GBDT) and E5 (5–25%).
  E4, E7, matched noise augmentation and the T3a/T3c screens are **single seed**.
- **Validation reuse.** Validation serves both for neural checkpoint selection and for
  reporting, so neural numbers are optimistically biased. Classical models have no such
  selection.
- **Normal class.** Only 5 Normal validation files (34 training). Normal-recall CIs are wide.
- **Fairness of design effort.** The Transformer kept the deployed configuration. The CNN was
  designed once and the classical models use defaults. No family got an architecture search,
  so a tuned Transformer might close part of the gap. Equal parameter counts do not mean
  equal compute (E6).
- **Synthetic perturbations.** White Gaussian noise and multiplicative gains only. No real
  sensor data, and no other machines or datasets.
- **Hardware rows.** Analytic and estimated, except T1.
- **Timing.** Training times were measured with shared GPUs.
- **Test split.** Not evaluated (by design; §11).

## 11. Frozen-protocol proposal and final test (NOT executed)

`artifacts/research/SP03_20261218/final_test_protocol_DRAFT.json` lists:
- 7 neural checkpoints with SHA-256: T1, T2, T3b and N1 (seed 42), and T1, T3b and N1 + noise;
- 4 classical configurations (LR and GBDT, spec and spec_amp), to be refit deterministically.
  The refit must reproduce the recorded validation predictions exactly before the test split
  is scored;
- metrics, the file-level bootstrap, and the paired comparisons.

`tools/research/sp03_final_test.py` runs only if the protocol status is `frozen` **and** the
SHA-256 of the approved file is passed with `--approve`. **It has not been run.**

Approval requires: (1) confirm or edit the model list, (2) set `status` to `frozen`, (3) pass
its hash. A Kaggle kernel for the run still has to be generated after approval.

## 12. Recommended next experiments

1. **Locked test evaluation** of the frozen models, once.
2. **Quantize the CNN** (INT8/INT10) and implement it with HLS on the Z-7020, measuring LUT,
   DSP, BRAM, latency and power against the Transformer. This is the decisive engineering
   comparison.
3. **Multi-seed E4 and noise-augmentation runs** (3 or more seeds), plus unseen severity
   combined with noise.
4. **Architecture fairness:** a small, equal-budget search for each family (Transformer
   depth/width/patching; CNN width/kernel; GBDT depth).
5. **Real or other data:** a second dataset (e.g. CWRU or Paderborn, leave-one-load-out), or
   lab recordings with real noise and gain variation.
6. **Combined noise and gain augmentation** for the amplitude-aware models, selected under the
   pre-declared robustness protocol.

## 13. Reproduction

```bash
python -m pytest tests/test_sp03_benchmark.py -q
python kaggle/sp03/build_kernels.py --t3 T3b          # T3b = R1 selection (GRS rule)
kaggle kernels push -p kaggle/sp03/cache              # then, after it completes:
kaggle kernels push -p kaggle/sp03/gpu-r1 ; kaggle kernels push -p kaggle/sp03/classical
kaggle kernels push -p kaggle/sp03/gpu-r2 ; kaggle kernels push -p kaggle/sp03/gpu-r3a
kaggle kernels push -p kaggle/sp03/gpu-r3b            # E5; independent of the T3 choice
kaggle kernels push -p kaggle/sp03/gpu-r2b ; kaggle kernels push -p kaggle/sp03/gpu-r2c
kaggle kernels output mehrdadsheikhabbasi/fpga-fault-sp03-<kernel> -p <dir>   # each run
python -m tools.research.sp03_report --runs artifacts/research/SP03_20261218/runs \
    --out artifacts/research/SP03_20261218/analysis --t3 T3b
```

Seeds: 42 (screening), plus 1 and 2 for the multi-seed runs. The noise seed is 20261218. The
bootstrap uses 2,000 resamples with seed 42.
