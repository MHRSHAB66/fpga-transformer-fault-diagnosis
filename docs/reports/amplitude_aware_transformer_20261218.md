# SP02 — Amplitude-aware Transformer: does per-window σ help, and at what cost?

**Date:** 2026-12-18 · **Experiment ID:** SP02 · **Branch:** `research/sp02-amplitude-aware`
(branched from `research/sp01-aggregation-spectrum`; Stage 1 reuses SP01's spectral features)
**Status:** software-measured, **validation only, single seed**. This is a preliminary
controlled comparison, not a multi-seed ablation. The test split was never loaded.

| | |
|---|---|
| Module | `tools/research/sp02_amplitude.py` |
| Kaggle kernel builder | `kaggle/sp02_amplitude/build_kernels.py` |
| Tests | `tests/test_sp02_amplitude.py` (7 pass, no data needed) |
| Results | `artifacts/research/SP02_20261218/` |

Not modified: the deployed model, weights, quantization constants, HLS sources, golden
vectors, bitstreams and presentation. No HLS synthesis or board run was performed. Both
models are new research checkpoints.

---

## 0. Answers

1. **Did amplitude information improve classification?** **Yes, at nominal sensor
   calibration.** Every validation metric improved, and every paired file-bootstrap 95%
   CI excludes zero:

   | Metric (validation) | A control | B amplitude-aware | B − A, 95% CI (pp) |
   |---|---|---|---|
   | Accuracy | 98.19% | 99.55% | +1.36 [+0.82, +2.08] |
   | Balanced accuracy | 98.00% | 99.37% | +1.37 [+0.75, +1.98] |
   | Macro-F1 | 96.10% | 99.45% | +3.35 [+2.28, +4.58] |

   The gain is not a checkpoint-selection artifact. From epoch 3 on, B's validation
   macro-F1 is above A's single best epoch (0.961) in 14 of 15 epochs; the exception is
   epoch 7, at 0.958.

2. **Did it improve Normal recall without unacceptable trade-offs?** Normal recall rose
   from 95.98% to 98.69% (+2.70 pp [+0.74, +4.51]). The false-alarm rate fell from 4.02%
   to 1.31%, and fault-detection recall rose from 99.53% to 99.99%.
   - Four of the five Normal validation recordings improved. One (`normal/14.336`) got
     slightly worse, 94.7% → 93.9%, and B introduced a new error type there: 11 windows
     classified as bearing fault.
   - With only 5 Normal validation files, the Normal-recall CI is wide.
   - The real trade-off is item 3.

3. **Did it reduce robustness to sensor gain?** **Yes, sharply.** The control A is exactly
   gain-invariant: 0 changed predictions under ×0.5, ×2 and a ±50% per-channel draw,
   with tokens recomputed from scaled raw data. For B:
   - **Common gain on all channels.** At ×1.1, B's Normal recall falls to 94.2% (below A).
     At ×1.25 it falls to 83.7%, and at ×2 to 42.9%. B's balanced accuracy is at or
     above A's only for gains from ×0.8 to ×1.1; at ×0.63 the two are about equal
     (97.96% vs 98.00%).
   - **Independent per-channel errors.** With ±10% errors, 1 of 5 random draws drops
     Normal recall to 85.9%. With ±50% errors, all 5 draws are worse than A
     (balanced accuracy 72–91%).
   - **One channel off by 2×.** A single channel at ×0.5 or ×2 can be catastrophic. Normal
     recall goes to 0.2% (radial_b1 ×0.5), 0.1% (tangential_b1 ×2) or 11% (microphone ×0.5).

4. **Enough evidence for a multi-seed experiment? For FPGA implementation?**
   - **A multi-seed study: yes.** The effect is large, consistent across epochs, and
     consistent with the Stage 1 probes.
   - **FPGA implementation: not yet.** The calibration fragility must be addressed first,
     for example with gain-augmented training or gain-invariant amplitude features
     (§7). The hardware cost itself is very small (§6).

---

## 1. Motivation and design

**Why amplitude might help.** The deployed SEQ=256 model z-scores every window and channel
before 4:1 token aggregation (SP01 §1), so it never sees the absolute vibration level.
SP01 found that the apparently class-discriminative 22 kHz line was really a proxy for
low-frequency vibration level (bearing-vs-rest AUC 0.79/0.80 for 0–6.25 kHz RMS). That
suggests absolute level is useful. SP02 gives the model the 8 per-channel window standard
deviations σ_c, the exact statistic the z-score divides by. The deployed core also computes
it on chip (§6).

**Data.**
- Split: unchanged file-level split, seed 42. Train 1,365 files / 333,060 windows;
  validation 195 files / 47,580 windows. Files per class (N/I/M/B): train 34/233/349/749,
  validation 5/33/50/107.
- Window 1024, stride 1024, aggregation factor 4, SEQ=256, all 8 channels.
- Locally verified: the tokens built here are bit-identical to `build_X_y_from_file_index`.
- The test split (391 files) was only listed, to assert that it is disjoint.

**Amplitude feature.** σ_c is the population standard deviation of the raw float32 window,
the same value `normalize_windows_array` uses. Stage 2 uses
z_c = (ln(σ_c + 1e-8) − μ_c) / s_c, with μ and s fitted on all 333,060 train windows only
(`stage2/amp_standardizer.json`).

**Models.**

| | A — control | B — amplitude-aware |
|---|---|---|
| Encoder | TransformerBaseline: d=32, 4 heads, FFN 64, 1 layer, mean pooling | identical |
| Head | LN(32) → Linear(32→16) → GELU → Dropout → Linear(16→4) | LN(32) ‖ z(8) → Linear(**40**→16) → GELU → Dropout → Linear(16→4) |
| Parameters | 9,492 | 9,620 (+128) |
| MACs per window | 6,357,568 | 6,357,696 (+128, +0.002%) |

B is built from A's initialization. The amplitude columns of the first head Linear start at
zero, so **B ≡ A at initialization**; the measured maximum logit difference on Kaggle was
0.0. The only change is the amplitude pathway, which is concatenated after pooling. It adds
no tokens.

**Training (both arms identical).**
- The same configuration as the deployed SEQ=256 "scratch" run: Adam with a constant
  learning rate of 1e-3 (the original run had no schedule), batch 64, at most 30 epochs,
  early stopping with patience 6 on validation macro-F1, and the best validation macro-F1
  checkpoint kept.
- Class-weighted cross-entropy with weights n/(4·n_k).
- Seed 42. A dedicated shuffle generator gives both arms an **identical batch order**.
- Run on a Kaggle Tesla T4 with torch 2.11.0.

The control was retrained rather than taken from history. It reproduces the historical
run closely: best validation macro-F1 0.9610 at epoch 27, against 0.9634 at epoch 22 for
the historical scratch run.

## 2. Execution and provenance

| Run | Kaggle kernel (private) | Version | Hardware | Wall time | Outcome |
|---|---|---|---|---|---|
| Stage 1 | `mehrdadsheikhabbasi/fpga-fault-sp02-stage1-amplitude-probe` | v1 | CPU | — | failed: template called `nvidia-smi` on a CPU machine (before any data work; log kept) |
| Stage 1 | same | **v2** | CPU, 4 cores | 754 s | complete |
| Stage 2 | `mehrdadsheikhabbasi/fpga-fault-sp02-stage2-amplitude-transformer` | **v1** | Tesla T4 | 3,581 s (data 1,323 s, A 1,407 s, B 798 s) | complete |

- **Source integrity.** Each kernel asserts by SHA-256 that the attached `fpga-fault-src`
  dataset (2026-11-11 upload) matches the local `config.py`, `load_data.py`,
  `make_dataloaders.py`, `prepare_dataset.py`, `token_aggregation.py` and
  `transformer_baseline.py`.
- **Embedded modules.**
  - The Stage 2 copy of `sp02_amplitude.py` is byte-identical to the committed module
    (SHA-256 prefix 5560b713).
  - The Stage 1 copy differs only by the later-added local `report` command.
  - The SP01 module copy is identical to the committed SP01 file.
- **Logs.** Kaggle logs are in `kaggle_logs/`.
- **Checkpoint reload.** The downloaded checkpoints were reloaded locally on two validation
  files. They reproduce Kaggle's logits to within 1.3·10⁻⁵ (CPU against GPU), with
  identical predictions and bit-identical σ.
- **Sanity checks.** `sanity_checks.json` holds 22 checks, all passing. They include an
  independent recomputation of every headline metric from the saved predictions, the
  coverage counts, B ≡ A at initialization, the parameter counts, A's end-to-end gain
  invariance, the agreement of the fast gain method with the end-to-end method, and the
  reproduction of SP01's spectral probe (99.72% against 99.70%).

## 3. Stage 1 — is there amplitude information?

`stage1/stage1_results.json`, `stage1_probe_metrics.csv`, `fig01`, `fig02`

**Method.** The probes are fixed and untuned: StandardScaler (fitted on train) plus
LogisticRegression(C=1, balanced classes), and HistGradientBoosting (balanced classes,
seed 42). They are trained on every 8th train window (42,315 windows; the SP01 protocol)
and evaluated on **all** 47,580 validation windows. 95% CIs come from a stratified
validation-file bootstrap with 2,000 resamples.

| Features | Classifier | Accuracy | Balanced accuracy [CI] | Macro-F1 | Normal recall [CI] | False-alarm rate | Fault recall |
|---|---|---|---|---|---|---|---|
| σ (8) | LR | 77.96 | 78.27 [68.1, 86.0] | 68.40 | 71.80 [33.9, 98.2] | 28.20 | 93.17 |
| **log σ (8)** | LR | 82.75 | **84.77** [81.2, 88.1] | 74.11 | **92.21** [87.2, 97.1] | 7.79 | 94.66 |
| σ or log σ | GBDT | 96.64 | 96.27 [94.5, 97.8] | 95.38 | 98.85 [98.6, 99.1] | 1.15 | 99.74 |
| spectral (136, SP01 "C") | LR | 99.80 | 99.61 [99.45, 99.77] | 99.54 | 99.02 [98.4, 99.6] | 0.98 | 99.96 |
| spectral + **log σ** | LR | 99.88 | **99.85** [99.78, 99.92] | 99.78 | **99.75** [99.6, 99.9] | 0.25 | 99.98 |
| spectral + σ | LR | 99.82 | 99.70 [99.57, 99.84] | 99.62 | 99.34 [98.9, 99.8] | 0.66 | 99.97 |
| spectral | GBDT | 99.89 | 99.64 [99.35, 99.85] | 99.68 | 98.93 [97.8, 99.8] | 1.07 | 99.98 |
| spectral + σ or log σ | GBDT | 99.95 | 99.83 [99.69, 99.97] | 99.89 | 99.51 [99.0, 100] | 0.49 | 100.00 |

All values are percentages. Per-class precision and recall and the confusion matrices are
in the JSON and CSV files.

**Paired differences** (percentage points, 95% CI):

| Comparison | Balanced accuracy | Normal recall | False-alarm rate |
|---|---|---|---|
| LR: spectral + log σ − spectral | +0.24 [+0.13, +0.36] | +0.74 [+0.33, +1.15] | −0.74 [−1.15, −0.33] |
| LR: spectral + σ − spectral | +0.10 [+0.05, +0.14] | — | — |
| LR: log σ − σ (amplitude only) | +6.50 [+0.05, +15.6] | +20.4 [−3.9, +57.3] | — |
| GBDT: spectral + amplitude − spectral | +0.19 [+0.02, +0.39] | +0.57 [−0.08, +1.31] | — |

**Findings.**
- Eight amplitude numbers alone carry substantial class information: 96.3% balanced
  accuracy with trees, against 25% chance.
- Amplitude adds information on top of the already near-saturated spectral features. The
  gain is concentrated in Normal recall and false alarms.
- **log σ is the better encoding for linear and neural models.** It is better on amplitude
  alone and as an addition to spectral features. Trees are invariant to the monotone
  transform, as expected. This supports the log choice for Stage 2.

**Per-channel class-balanced AUC, Normal vs fault, for −log σ** (train/validation;
> 0.5 means Normal has lower amplitude):

| tachometer | axial_b1 | radial_b1 | tangential_b1 | axial_b2 | radial_b2 | tangential_b2 | microphone |
|---|---|---|---|---|---|---|---|
| 0.53/0.55 | 0.63/0.61 | 0.72/0.72 | 0.77/0.77 | 0.37/0.42 | 0.60/0.56 | 0.76/0.74 | 0.47/0.44 |

Normal is quieter on the b1 radial/tangential and b2 tangential channels but louder than
imbalance on axial_b2 (fig02). Amplitude is informative through its multivariate
pattern, not as a simple "quiet means healthy" rule.

## 4. Stage 2 — matched Transformer training

`stage2/stage2_results.json`, `stage2_metrics.csv`, `fig03`–`fig06`

### 4.1 Training

| | A control | B amplitude-aware |
|---|---|---|
| Selected epoch (best validation macro-F1) | 27 | 11 |
| Epochs run | 30 (budget reached) | 17 (early stop) |
| Best validation macro-F1 | 0.9610 | 0.9945 |
| Train loss at the selected epoch | 0.059 | 0.022 |
| Wall time on T4 | 1,407 s | 798 s |

B's validation macro-F1 is 0.968 at epoch 3 and stays at or above 0.958 from then on.
From epoch 3 on it exceeds A's best (0.961) in 14 of 15 epochs, all except epoch 7. A first
reaches 0.95 at epoch 23 (fig03). A's validation Normal recall is unstable across
epochs (0.81–0.996); B's stays between 0.987 and 1.000.

**Caveat.** A was still improving when it hit the 30-epoch budget, which is the same budget
as the deployed run. More epochs might narrow the gap, so the comparison holds at equal
budget only.

### 4.2 Validation metrics (selected checkpoints)

| | A control | B amplitude-aware | B − A, paired 95% CI (pp) |
|---|---|---|---|
| Accuracy | 98.19 [97.43, 98.77] | **99.55** [99.19, 99.82] | +1.36 [+0.82, +2.08] |
| Balanced accuracy | 98.00 [97.49, 98.49] | **99.37** [98.72, 99.84] | +1.37 [+0.75, +1.98] |
| Macro-F1 | 96.10 [94.78, 97.29] | **99.45** [99.03, 99.79] | +3.35 [+2.28, +4.58] |
| Normal recall | 95.98 [94.84, 97.30] | **98.69** [96.23, 100] | +2.70 [+0.74, +4.51] |
| False-alarm rate (Normal → fault) | 4.02 | **1.31** | −2.70 [−4.51, −0.74] |
| Fault-detection recall | 99.53 | **99.99** | +0.47 [+0.26, +0.71] |
| Missed-fault rate (fault → Normal) | 0.48 | 0.009 | — |
| Precision N / I / M / B | 84.2 / 95.6 / 98.0 / 99.9 | 99.7 / 99.4 / 99.4 / 99.7 | — |
| Recall N / I / M / B | 96.0 / 99.7 / 98.7 / 97.6 | 98.7 / 99.8 / 99.4 / 99.6 | — |

All values are percentages. B changes the prediction for 952 of 47,580 windows.

**Confusion matrices** (rows true, columns predicted, order N/I/M/B; fig04):

```
A: N [1171     0    49     0]     B: N [1204     0     5    11]
   I [   9  8028    13     2]        I [   0  8036    16     0]
   M [ 117    12 12046    25]        M [   2     0 12125    73]
   B [  94   354   186 25474]        B [   2    47    56 26003]
```

The largest gains are bearing windows no longer called imbalance (354 → 47) and fewer
faults called Normal (220 → 4). The largest gain for the Normal row is Normal windows no
longer called misalignment (49 → 5). The only new error pattern is 11 Normal windows called
bearing fault, all in one file.

### 4.3 Per-file evidence (fig06, `stage2_per_file.csv`)

The five Normal validation recordings (244 windows each, % classified Normal):

| File | A | B | A predictions N/I/M/B | B predictions N/I/M/B |
|---|---|---|---|---|
| normal/57.9584 | 96.7 | **99.6** | 236/0/8/0 | 243/0/1/0 |
| normal/23.552 | 95.5 | **100** | 233/0/11/0 | 244/0/0/0 |
| normal/32.9728 | 98.4 | **100** | 240/0/4/0 | 244/0/0/0 |
| normal/14.336 | **94.7** | 93.9 | 231/0/13/0 | 229/0/4/11 |
| normal/59.5968 | 94.7 | **100** | 231/0/13/0 | 244/0/0/0 |

All 195 validation files (B better / worse / equal, by per-file correct fraction):

| Class | Files | B better | B worse | Equal | Mean A → B | Worst file A → B |
|---|---|---|---|---|---|---|
| Normal | 5 | 4 | 1 | 0 | 96.0 → 98.7 | 94.7 → 93.9 |
| Imbalance | 33 | 3 | 0 | 30 | 99.7 → 99.8 | 91.0 → 93.4 |
| Misalignment | 50 | 14 | 2 | 34 | 98.7 → 99.4 | 85.2 → 77.9 |
| Bearing | 107 | 45 | 1 | 61 | 97.6 → 99.6 | 61.1 → 85.7 |

No file falls below 50% under either model. One misalignment file got worse
(85.2% → 77.9%): amplitude can hurt individual recordings.

## 5. Gain robustness (synthetic, validation)

`gain_study`, `stage2_gain_study_B.csv`, `fig07`

**Method.**
- A multiplies every channel by a gain g before the z-score, so its tokens are unchanged:
  A is exactly invariant.
- B's amplitude input shifts by ln g. The grid recomputes B's head on cached pooled encoder
  outputs.
- The grid method agrees exactly with a full end-to-end recomputation (tokens and σ rebuilt
  from scaled raw windows): 1,600 and 1,378 changed windows at global ×0.5 and ×2 in both
  methods.
- In those end-to-end runs, A changed **0** predictions, including the ±50% per-channel
  case, where the largest token change was 3·10⁻⁵ from float rounding.

**Common gain on all 8 channels** (A is constant at 98.00% balanced accuracy and 95.98%
Normal recall):

| g | 0.5 | 0.63 | 0.8 | 0.9 | **1.0** | 1.1 | 1.25 | 1.6 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|
| B balanced accuracy | 95.0 | 98.0 | 99.2 | 99.4 | **99.4** | 98.1 | 95.3 | 91.7 | 84.1 |
| B Normal recall | 89.9 | 97.2 | 98.8 | 99.0 | **98.7** | 94.2 | 83.7 | 71.5 | 42.9 |
| B fault recall | 99.8 | 99.9 | 99.9 | 100.0 | **100.0** | 100.0 | 100.0 | 100.0 | 100.0 |

The response is asymmetric. Gain increases make healthy machines look faulty, so false
alarms rise. Gain decreases mainly cost misalignment and bearing recall. Among the tested
gains, B's balanced accuracy is at or above A's for 0.8 ≤ g ≤ 1.1, and about equal at 0.63.
B's Normal recall is at or above A's for 0.63 ≤ g ≤ 1.0 and falls below it at 1.1.

**Independent per-channel gains**, drawn log-uniform within ±s, 5 draws each:

| Spread | B balanced accuracy | B Normal recall |
|---|---|---|
| ±10% | 95.9–99.6 | 85.9–100 |
| ±25% | 95.5–99.5 | 86.1–99.8 |
| ±50% | 72.0–91.6 | 0.3–99.6 |

Even ±10% can drop Normal recall below A.

**Single channel at ×0.5 or ×2** (change in balanced accuracy, pp):

| Channel | ×0.5 | ×2 |
|---|---|---|
| tachometer | −0.5 | +0.2 |
| axial_b1 | −5.2 | −17.8 |
| radial_b1 | **−27.0** (Normal recall 0.2%) | −4.2 |
| tangential_b1 | −15.2 | **−27.8** (Normal recall 0.1%) |
| axial_b2 | −1.2 | −2.3 |
| radial_b2 | +0.2 | −2.6 |
| tangential_b2 | −3.6 | −0.6 |
| microphone | **−26.7** (Normal recall 11%) | −1.9 |

**Interpretation.** B's advantage depends on calibrated absolute levels. MAFAULDA comes from
one test rig with fixed sensors, so its validation set rewards absolute amplitude. A
deployment with replaced or re-mounted sensors, different amplifier settings, or a
different machine would not. The deployed model's gain invariance is a real robustness
property, and B gives up part of it.

## 6. Hardware implications (engineering estimates, not measured)

**Reuse of on-chip statistics.** The deployed raw-input core
(`hls/f1_int10_seq256/vitis/onchip_preprocess.h`, read only) already computes, per channel
and window:
- the exact sum of squared deviations Q = Σd²;
- k = (62 − bitlen(Q))/2;
- r = isqrt(Q·4ᵏ), a 31-bit value in [2³⁰, 2³¹).

Because σ_code = √(Q/1024), it follows that **log₂σ_code = log₂r − k − 5**. No extra pass
over the window and no square root are needed.

**Log approximation.**
- log₂r = 30 + log₂(r/2³⁰). The mantissa r/2³⁰ lies in [1, 2), so a 64-entry LUT indexed by
  its top 6 bits (12-bit entries) gives about 0.01 error in log₂ units. That is ≤ 0.02 of
  the feature's standard deviation (0.45–1.44 in ln units).
- A piecewise-linear interpolation would be more accurate at one extra multiply-add per
  channel.
- **No general logarithm unit is required.** k comes from the existing priority encoder.

**Folding constants.**
- ln σ_phys = ln2 · (log₂σ_code + log₂FS_c − 23), where FS_c is a power of two per the raw
  contract.
- The standardization z = (ln σ − μ)/s is affine per channel.
- So ln2, the FS_c offset, μ and s all fold into the 128 amplitude weights and 16 biases
  of the first head layer. Hardware computes only L_c = log₂σ_code in fixed point and then
  128 extra MACs.

**Arithmetic and parameters.**
- +128 weights. At INT10 that is 1,280 bits, about 160 B.
- +128 MACs per window, +0.002% of 6.36 M.
- 8 LUT lookups plus 8 adds.

**Resources (estimate).**
- The LUT ROM and adders are a few tens of LUTs.
- The header notes that all DSP48s (210) are already used by the Transformer, so the 128
  extra head MACs must time-share the existing head datapath or use LUT multipliers. A
  10×10-bit LUT multiplier is on the order of 100 LUTs.
- Post-route utilization must be measured by synthesis, which was not run.

**Latency (estimate).** If the extra MACs run sequentially in the head loop, they add about
128 cycles, roughly 1.3 µs at 100 MHz, against about 16 ms per inference (measured 60.9
inf/s). The impact is negligible.

**Quantization and verification.** Implementing B means:
1. a new INT10 calibration covering the amplitude input scale and the new weights;
2. a new integer reference;
3. new golden vectors, a new HLS top, a new bitstream, and board re-validation.

None of this was done.

**Calibration (the dominant cost).** B makes the classifier depend on absolute ADC-code
levels. Per-channel sensitivity, amplifier gain and FS_c must match training conditions.
The measurements above suggest single-digit-percent tolerance on several channels. The
deployed design's insensitivity to sensor gain would be lost unless the amplitude feature
is made gain-robust (§7).

## 7. Recommendations

1. **Multi-seed controlled study (justified).** Train A and B with 3–5 seeds, same budget,
   and add a longer-budget A (for example 60 epochs) to check whether A's gap is partly
   under-training. Report validation, then one locked test evaluation.
2. **Make amplitude robust before any FPGA work.** Compare, on the same protocol:
   - B trained with **random per-channel gain augmentation** (for example ±25%);
   - **relative amplitude features**, log σ_c − mean over channels of log σ, which are
     invariant to a common gain;
   - **coarse or clipped** log σ;
   - B **without the microphone and b1-radial amplitude**, the most gain-sensitive
     channels.

   Select by validation balanced accuracy *under a gain-perturbation protocol*, not at
   nominal gain only.
3. **FPGA only after (2).** If a robust variant keeps most of the gain, the hardware path is
   cheap (§6): reuse k and r, add a 64-entry LUT, +128 MACs, then re-quantize and
   re-verify the whole chain.
4. **Paper angle.** "Normalization-preserved amplitude side-channel for z-scored Transformer
   inputs: accuracy versus calibration robustness" is a clean, publishable trade-off study
   when combined with SP01.

## 8. Limitations

- **Single seed.** These results are preliminary.
- **Selection on validation.** Both checkpoints were selected on the same validation set
  they are scored on, so both are optimistically biased. B's advantage holds in 14 of 15
  epochs from epoch 3 on, so the bias does not create the difference.
- **Few Normal files.** Only 5 Normal validation files, so Normal-recall CIs are wide; the
  per-file table is the honest view.
- **Budget-bound control.** A reached its 30-epoch budget while still improving.
- **Synthetic gain model.** The gain study models only multiplicative gain. Offset, noise,
  frequency-response changes, mounting effects and other machines were not tested.
- **One dataset.** All evidence is MAFAULDA from one test rig. Absolute amplitude may encode
  rig- or session-specific levels (rotation speed, added masses) that do not transfer.
- **No test split.** Test performance is unknown by design.
- **Hardware figures are estimates.** No synthesis or board measurement was made.
- **Naming.** The end-to-end "per-channel spread 0.5 draw 0" scenario is an independent
  draw; its gains are listed in the JSON. It is not the same draw as the grid scenario of
  the same name.

## 9. Reproduction

```bash
python -m pytest tests/test_sp02_amplitude.py -q                 # local, no data
python -m tools.research.sp02_amplitude verify --n-files 4       # local, 4 CSV files
python kaggle/sp02_amplitude/build_kernels.py --amp-feature log
kaggle kernels push -p kaggle/sp02_amplitude/stage1              # Kaggle CPU, ~13 min
kaggle kernels push -p kaggle/sp02_amplitude/stage2              # Kaggle T4, ~60 min
kaggle kernels output mehrdadsheikhabbasi/fpga-fault-sp02-stage1-amplitude-probe -p <dir1>
kaggle kernels output mehrdadsheikhabbasi/fpga-fault-sp02-stage2-amplitude-transformer -p <dir2>
python -m tools.research.sp02_amplitude report --stage1 <dir1>/sp02_stage1 \
    --stage2 <dir2>/sp02_stage2 --out artifacts/research/SP02_20261218
```

Seed 42 is used everywhere: the split, model initialization, the shuffle generator, the
bootstrap and the gain draws. The bootstrap uses 2,000 resamples. Not versioned (`*.npz` is
git-ignored): `stage1/stage1_sigma.npz` (11 MB of per-window σ, regenerable by Stage 1).
The Stage 1 prediction file and the Stage 2 logit file are force-added as evidence.
