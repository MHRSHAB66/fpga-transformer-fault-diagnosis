# SP03 quick experiment: amplitude-aware CNN vs. Transformer (preliminary)

Branch `research/sp03-followup-attention-audit` · 2026-12-26 · validation data only (the
original held-out test split was not read) · no HLS / Vivado / board work.

**Question.** In SP03, T2 (the amplitude-aware Transformer) was the most noise-robust model
trained on clean data. Does that come from the Transformer architecture or from the 8 extra
amplitude features? SP03 compared T2 against a CNN that never saw amplitude, so it could not
tell these apart. This experiment adds the missing cell, C2, to make a 2×2 design.

| | tokens only | tokens + 8 standardized ln σ |
|---|---|---|
| **Transformer** (SEQ=256, d=32, 4 heads, 1 layer) | T1 | T2 |
| **CNN** (SP03 N1) | C1 | **C2 (new)** |

**Status.**
- **Original SP03 protocol (§3):** complete, 3 seeds.
- **Corrected protocol `random_p2` and the `bear35` / `imb35` confound hold-outs (§6):**
  complete for seed 42, and the corrected results confirm the original ones.
- **Seeds 1 and 2 under the corrected protocol:** running on Kaggle (kernel
  `fpga-fault-sp03f-run-amp2x2s`).

The two protocols are reported in separate tables and never mixed.

## 1. Summary

1. **Clean data: amplitude only helps the Transformer, because T1 underfits.** T2 − T1 =
   +1.6 pp balanced accuracy (3 seeds, same sign in every seed). The CNN is already at
   100 %, so amplitude adds nothing (C2 − C1 = 0.0 pp). With amplitude, the two
   architectures are equal (T2 − C2 = −0.2 pp).
2. **0 dB noise: T2 beats C2 by +24.1 pp** (77.4 ± 5.0 % vs 53.3 ± 5.4 %). T2 wins in all
   3 seeds (+23.8, +33.3, +15.2 pp), and every per-seed recording-level 95 % CI excludes 0.
   Neither model was trained with noise augmentation.
3. **Amplitude does not make the CNN noise-robust.** C2 − C1 at 0 dB is +0.2 pp on average,
   with mixed signs across seeds (−4.0, −2.3, +6.8 pp). For the Transformer the same
   amplitude input gives +15.4 pp (T2 − T1; +18.9, +17.3, +10.1 pp).
4. **So T2's noise robustness is an interaction, not a main effect of either factor.** The
   interaction (T2 − T1) − (C2 − C1) at 0 dB is +15.3 pp, positive in all 3 seeds. Its per-seed
   CI excludes 0 for seeds 42 and 1 but not for seed 2 (+3.3 pp, CI [−1.1, +7.6]). Without
   amplitude the architecture gap at 0 dB is smaller and less consistent (T1 − C1 = +8.8 pp;
   +0.9 pp, not significant, at seed 42).
5. **The CNN learns to ignore amplitude; the Transformer relies on it.** Under the SP03 gain
   suite, C2 stays almost gain-invariant: GRS 1.000, worst of 69 scenarios 99.1 ± 0.5 %.
   T2 is gain-sensitive: GRS 0.961, worst 61.6 ± 9.6 %. T2's noise robustness and its gain
   sensitivity are two sides of the same reliance on ln σ.
6. **Generalization (seed 42, single run each):** C2 ≥ C1 on every hold-out. On unseen
   highest severity, C2 scores 94.8 % vs T2 92.5 % (C1 91.1 %, T1 77.7 %). One seed is not
   enough to rank T2 against C2 here.

**Interpretation (preliminary).** The data does **not** support "attention extracts more
noise-robust features". The more likely explanation is about which features each model ends
up relying on. T1 does not fit the tokens perfectly (98.1 % clean), so when amplitude is
offered the Transformer leans on it. White noise at 0 dB changes every channel's ln σ by the
same amount (about +0.35, a factor √2), so a model that relies on amplitude degrades slowly
under noise. The CNN fits the tokens perfectly before amplitude can matter, so it keeps
relying on token shape, which white noise destroys. This mechanism is a hypothesis
consistent with the gain results, not something this experiment proves. One test is in §7.

## 2. Setup (original SP03 protocol)

- **Code:** `tools/research/sp03_benchmark.py`, new family `N1amp`. Cache and evaluation are
  unchanged: the SP03 cache kernel was reused, and noise / gain / CI code is shared with
  the T1 / T2 / N1 runs.
- **Recipe (identical to T1, T2, C1):** Adam 1e-3, batch 64, class-weighted cross-entropy, at
  most 60 epochs, patience 12, checkpoint = best macro-F1 on the selection set. No gain or
  noise augmentation. Seed 42 controls initialization and batch order.
- **C2 = N1 with the T2 amplitude input:**
  - Same N1 backbone (conv k7/5/5, 16/32/32 channels, BN + ReLU, strides 1/2/2) followed by
    global average pooling and N1's dropout.
  - The 8 ln σ values are concatenated after pooling, with the same ln σ definition as T2
    and the same standardizer, fitted on training windows only.
  - Head: `Linear(40, 4)`. The amplitude columns start at zero, so at initialization C2(x, z)
    equals C1(x) bit-exactly for every z. T2 uses the same convention.
  - Tested in `tests/test_sp03_amp_cnn.py`. The test also checks that C2 is the same network
    as the follow-up zoo's `CNN:N1,amp=8`.
  - The backbone is not enlarged. The head stays a single linear layer like N1's; T2 keeps
    its own LN → Linear → GELU → Linear head.
- **Protocol caveat:** in the original SP03 protocol the checkpoint is **selected on the same
  validation set it is reported on** (195 recordings). The corrected protocol (§6) removes
  this.
- **Noise:** the cached SP03 V4 realizations, seed 20261218, identical for every model.
- **Gain:** the SP03 69-scenario suite plus GRS.
- **CIs:** paired, recording-level, class-stratified bootstrap (2,000 resamples, the same
  resamples for all four models).
- **Small-sample caveat:** the validation set has only **5 Normal recordings**, so Normal
  recall and false-alarm rate move in steps of whole recordings, and their CIs understate the
  true uncertainty.
- **Existing runs reused, not retrained:** T1, T2 and C1 for seeds 42, 1, 2 (SP03 R1 / R2 /
  R2c) and the three hold-outs at seed 42 (R3a).

## 3. Results

### 3.1 Clean validation (3 seeds, mean)

| Model | Accuracy | Balanced acc. | Macro-F1 | Normal | Imbalance | Misalign. | Bearing | Normal false-alarm |
|---|---|---|---|---|---|---|---|---|
| T1 | 98.61 | 98.1 ± 0.4 | 97.22 | 95.5 | 99.5 | 99.5 | 98.1 | 4.48 |
| T2 | 99.73 | 99.8 ± 0.1 | 99.69 | 99.8 | 99.9 | 99.7 | 99.7 | 0.25 |
| C1 | 99.99 | 100.0 ± 0.0 | 99.99 | 100.0 | 100.0 | 100.0 | 100.0 | 0.03 |
| C2 | 100.00 | 100.0 ± 0.0 | 100.00 | 100.0 | 100.0 | 100.0 | 100.0 | 0.00 |

All values are window-level percentages; recall per class.

### 3.2 Noise robustness (balanced accuracy %, 3 seeds, mean ± sd; no noise augmentation)

| Model | clean | 30 dB | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|---|---|
| T1 | 98.1 ± 0.4 | 98.1 ± 0.4 | 97.9 ± 0.5 | 93.9 ± 0.6 | 78.1 ± 2.1 | 61.9 ± 1.0 | 42.6 ± 1.3 |
| T2 | 99.8 ± 0.1 | 99.8 ± 0.1 | 99.7 ± 0.1 | 99.4 ± 0.2 | 96.0 ± 1.8 | **77.4 ± 5.0** | 61.9 ± 7.8 |
| C1 | 100.0 ± 0.0 | 100.0 | 100.0 | 98.7 ± 0.6 | 83.5 ± 7.3 | 53.1 ± 6.2 | 41.1 ± 1.1 |
| C2 | 100.0 ± 0.0 | 100.0 | 100.0 | 99.5 ± 0.6 | 88.8 ± 7.8 | **53.3 ± 5.4** | 40.0 ± 4.8 |

![Noise robustness](../../artifacts/research/SP03_FOLLOWUP/amplitude_aware_cnn/analysis/noise_robustness.png)

Per-class recall at 0 dB (3-seed mean, %):

| Model | Normal | Imbalance | Misalign. | Bearing | Normal false-alarm |
|---|---|---|---|---|---|
| T1 | 0.8 | 65.4 | 99.4 | 82.1 | 99.2 |
| T2 | 25.5 | 90.6 | 98.2 | 95.1 | 74.5 |
| C1 | 12.7 | 8.1 | 94.2 | 97.5 | 87.3 |
| C2 | 11.6 | 10.1 | 91.8 | 99.7 | 88.4 |

Most of T2's advantage at 0 dB comes from **imbalance** recall (90.6 % vs about 10 % for
both CNNs). Imbalance is the class where amplitude is most informative, because added mass
raises vibration level. No model is usable for Normal at 0 dB: every false-alarm rate is
above 74 %.

### 3.3 Effects (balanced accuracy, percentage points)

| Contrast | clean | 10 dB | 0 dB | −5 dB | 0 dB per seed (42 / 1 / 2) |
|---|---|---|---|---|---|
| Amplitude, Transformer: T2 − T1 | +1.6 | +5.5 | **+15.4** | +19.3 | +18.9 / +17.3 / +10.1 |
| Amplitude, CNN: C2 − C1 | 0.0 | +0.8 | **+0.2** | −1.1 | −4.0 / −2.3 / +6.8 |
| Architecture, no amplitude: T1 − C1 | −1.8 | −4.8 | +8.8 | +1.6 | +0.9 / +13.7 / +11.9 |
| Architecture, with amplitude: T2 − C2 | −0.2 | −0.1 | **+24.1** | +21.9 | +23.8 / +33.3 / +15.2 |
| Interaction (T2 − T1) − (C2 − C1) | +1.6 | +4.7 | **+15.3** | +20.3 | +22.8 / +19.6 / +3.3 |

Paired recording-level 95 % CIs at 0 dB, by seed:

| Contrast | seed 42 | seed 1 | seed 2 |
|---|---|---|---|
| T2 − T1 | +18.9 [14.7, 22.6] | +17.3 [11.5, 23.4] | +10.1 [7.1, 13.2] |
| C2 − C1 | −4.0 [−6.1, −2.0] | −2.3 [−3.9, −0.9] | +6.8 [4.5, 9.1] |
| T1 − C1 | +0.9 [−4.1, 5.9] | +13.7 [9.7, 17.2] | +11.9 [8.6, 14.7] |
| T2 − C2 | +23.8 [20.1, 27.7] | +33.3 [27.0, 39.6] | +15.2 [10.3, 19.6] |
| Interaction | +22.8 [17.4, 27.6] | +19.6 [14.8, 25.0] | +3.3 [−1.1, 7.6] |

Clean, seed 42: T2 − T1 = +1.9 [0.8, 3.4], C2 − C1 = 0.0 [0.0, 0.1], T1 − C1 = −2.0
[−3.5, −1.0], T2 − C2 = −0.1 [−0.3, −0.0].

The CIs resample recordings, not training runs. The C2 − C1 sign flipping between seeds,
with each CI excluding 0, shows that seed-to-seed variance dominates this effect. Across
seeds the C2 − C1 effect is null.

### 3.4 Gain sensitivity (SP03 69-scenario suite, 3 seeds)

T1 and C1 are invariant by construction: their only input is z-scored tokens.

| Model | GRS | Worst of 69 | Common gain 0.5–2 (min) | Per-channel r = 2 (min) | Mic preamp ×0.5 | All accelerometers ×2 |
|---|---|---|---|---|---|---|
| T2 | 0.961 ± 0.001 | 61.6 ± 9.6 | 92.2 ± 2.3 | 62.8 ± 11.0 | 70.6 ± 0.7 | 73.1 ± 2.2 |
| C2 | **1.000 ± 0.000** | **99.1 ± 0.5** | 99.3 ± 0.4 | 99.6 ± 0.3 | 100.0 ± 0.0 | 99.1 ± 0.5 |

C2's worst scenario is "all accelerometers ×2" in every seed. T2's worst is a single radial
channel ×0.5 (seed 42) or a log-uniform r = 2 draw. **C2 is not gain-sensitive the way T2 is.**
Its amplitude head weights are non-zero, but its decisions hardly depend on them.

### 3.5 Generalization (seed 42, one model per hold-out, trained on its own split)

Balanced accuracy on the report set (%):

| Hold-out | T1 | T2 | C1 | C2 |
|---|---|---|---|---|
| Unseen speed band (speed_mid) | 96.0 | 99.5 | 99.5 | **100.0** |
| Unseen middle severity (sev_mid) | 93.0 | 99.2 | 99.9 | **100.0** |
| Unseen highest severity (sev_max_nmid) | 77.7 | 92.5 | 91.1 | **94.8** |

In `sev_max_nmid`, C2 improves bearing recall over C1 (91.0 vs 74.7 %) and loses a little
imbalance recall (88.5 vs 91.4 %). T2's imbalance recall there is 76.4 %. These are single
runs, so they show direction only.

## 4. Cost

| Model | Parameters | MACs / window | Δ vs. no-amplitude model |
|---|---|---|---|
| T1 | 9,492 | 6,357,568 | — |
| T2 | 9,620 | 6,357,696 | +128 params, +128 MACs |
| C1 | 8,948 | 884,864 | — |
| C2 | 8,980 | 884,896 | +32 params, +32 MACs |

MACs come from the analytic counter `sp03f_models.cost` at L = 256 tokens, with BatchNorm
folded. Computing ln σ needs 8 extra sums of squares per window (1,024 × 8 multiply-adds),
which neither column includes. C2 costs 7.2× fewer MACs than T2.

**Training (Kaggle, 2 × Tesla T4, 2 worker processes per GPU):**
- Kernel `fpga-fault-sp03-gpu-c2amp`: 6 jobs in **30.3 min wall time**, about 0.5 GPU-session
  hours, against an estimate of under 1 h.
- C2 training time per job: 16.5 / 7.0 / 13.7 min (random split, seeds 42 / 1 / 2) and
  8.1 / 5.4 / 10.3 min (speed_mid / sev_mid / sev_max_nmid), with best epochs between 6
  and 36.
- For comparison, T2's random-split jobs took 94 / 26 / 39 min in SP03. Timings from shared
  GPUs are indicative only.

## 5. What this does and does not show

- **Shown, within the original SP03 protocol (3 seeds):** giving a CNN the same amplitude
  features does not reproduce T2's noise robustness. T2's 0 dB advantage over C2 is large
  and consistent across seeds.
- **Not shown:** that the Transformer is the better architecture. Clean accuracy, gain
  robustness, cost and the hold-out results all favour C2 or tie. The 0 dB advantage comes
  together with T2's strong gain sensitivity, and noise-augmented training already gives
  other models better 0 dB numbers (SP03: GBDT-spec_amp + noise 96.9 %, CNN + noise 96.4 %).
- **Caveats:**
  - Checkpoints are selected on the reported set (original protocol).
  - Only 5 Normal recordings.
  - The bootstrap CIs cover recording sampling, not training variance.
  - Hold-outs are single runs.
  - Only one way of feeding amplitude (late fusion after pooling) was tested.

## 6. Corrected protocol (`random_p2`) and confound hold-outs, seed 42

- **Harness and recipe:** follow-up harness `sp03f_harness.py`, recipe R0 (identical to the
  SP03 recipe), seed 42, no gain or noise augmentation.
- **Kernel:** `fpga-fault-sp03f-run-amp2x2`, 12 jobs in 77 min wall time on 2 × T4 (about
  1.3 GPU-session hours, against an estimate of about 2.5 h).
- **`random_p2`:** the checkpoint is selected on 15 % of the training recordings of every
  setup, so the reported validation set (195 recordings) is never used for selection.
- **Reused checkpoints:** T1 and C1 are the existing S1 checkpoints `S1_B0_*_R0_p2_s42`,
  re-evaluated with no training. Their clean confusion matrices equal the S1 results
  exactly.
- **Noise and gain:** white-noise realizations come from the follow-up suite's fixed
  generator and are identical for all four models. The gain suite is the follow-up one
  (14 scenarios), so the numbers are not comparable one-for-one with §3.

### 6.1 Clean and noise (balanced accuracy %)

| Model | clean | 30 dB | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|---|---|
| T1 | 98.2 | 98.2 | 98.2 | 94.5 | 77.7 | 63.0 | 39.8 |
| T2 | 99.8 | 99.7 | 99.8 | 99.7 | 98.2 | **84.7** | 71.9 |
| C1 | 100.0 | 100.0 | 99.9 | 98.7 | 89.1 | 54.2 | 40.2 |
| C2 | 100.0 | 100.0 | 100.0 | 99.9 | 92.7 | **54.4** | 38.0 |

Clean details:

| Model | Accuracy | Macro-F1 | Normal | Imbalance | Misalign. | Bearing | Normal false-alarm |
|---|---|---|---|---|---|---|---|
| T1 | 97.95 | 96.50 | 97.0 | 99.9 | 98.8 | 97.0 | 2.95 |
| T2 | 99.74 | 99.67 | 99.7 | 100.0 | 99.7 | 99.7 | 0.33 |
| C1 | 99.99 | 99.98 | 99.9 | 100.0 | 100.0 | 100.0 | 0.08 |
| C2 | 100.00 | 100.00 | 100.0 | 100.0 | 100.0 | 100.0 | 0.00 |

Per-class recall at 0 dB: T2 has Normal 48.3, imbalance 96.4, misalignment 98.7, bearing 95.6
(false-alarm 51.7 %). C2 has Normal 15.2, imbalance 12.7, misalignment 89.7, bearing 100.0
(false-alarm 84.8 %).

### 6.2 Effects (pp, paired recording-level 95 % CI)

| Contrast | clean | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|
| T2 − T1 | +1.6 [1.0, 2.4] | +20.5 [18.3, 22.8] | **+21.8 [14.3, 29.2]** | +32.2 [28.4, 36.1] |
| C2 − C1 | 0.0 [0.0, 0.1] | +3.7 [2.5, 5.0] | **+0.2 [−1.6, 2.0]** | −2.2 [−3.5, −0.9] |
| T1 − C1 | −1.8 [−2.7, −1.2] | −11.4 [−16.3, −6.2] | +8.8 [5.0, 12.3] | −0.5 [−2.2, 1.4] |
| T2 − C2 | −0.2 [−0.4, −0.1] | +5.5 [1.6, 11.5] | **+30.4 [20.5, 39.4]** | +33.9 [30.1, 37.7] |
| Interaction | +1.5 [1.0, 2.3] | +16.9 [14.0, 19.7] | **+21.6 [13.1, 29.7]** | +34.4 [30.2, 38.3] |

### 6.3 Gain (follow-up suite, 14 scenarios)

| Model | Worst | Common gain (min) | Per-channel (min) | Calibration (min) |
|---|---|---|---|---|
| T2 | 67.7 (all accelerometers ×2) | 85.2 | 83.2 | 67.7 |
| C2 | **99.6** (all accelerometers ×2) | 99.6 | 100.0 | 99.6 |

### 6.4 Confound hold-outs (each model trained on its own split)

| Hold-out (report set) | Metric | T1 | T2 | C1 | C2 |
|---|---|---|---|---|---|
| `bear35`: bearing 35 g, 173 recordings | bearing recall (%) | 48.8 | 81.3 | 70.4 | **87.2** |
| | recording-vote errors | 85 | 29 | 44 | **15** |
| | windows called imbalance | 21,057 | 7,735 | 12,378 | **4,982** |
| `imb35`: imbalance 35 g, 32 recordings | imbalance recall (%) | 72.8 | 65.6 | 66.6 | **74.9** |
| | recording-vote errors | 7 | 10 | 8 | 9 |

In `bear35`, most errors are bearing windows called imbalance, the confound found in the
audit. Amplitude reduces that error for **both** architectures here: T2 − T1 = +32.5 pp and
C2 − C1 = +16.8 pp, and C2 is best. In `imb35` the four models are close. With 32
recordings, one seed cannot separate them.

### 6.5 Corrected vs. original protocol

The corrected protocol reproduces every qualitative finding of §3:
- amplitude helps only the Transformer on clean data and under noise;
- C2 ≈ C1 at 0 dB;
- T2 − C2 at 0 dB is large (+30.4 pp here vs +23.8 pp for seed 42 in §3);
- C2 is gain-invariant and T2 is not.

T2 at 0 dB is higher here (84.7 vs 80.1 % for seed 42 in §3). This is one seed with a
different noise generator, so it is not evidence that the corrected protocol favours T2.
Three-seed confirmation under `random_p2` is running.

## 7. Suggested next steps (not started)

1. (Running) seeds 1 and 2 for all four models under `random_p2`, as the brief specifies,
   because seed 42 confirmed a meaningful T2 − C2 difference at 0 dB.
2. **Test the reliance mechanism directly:** evaluate T2 and C2 at 0 dB with the amplitude
   input replaced by its training mean, and with clean ln σ alongside noisy tokens. If T2's
   advantage disappears when amplitude is neutralized, the amplitude mechanism is confirmed.
3. A C2 variant that *must* use amplitude (for example token dropout during training) would
   show whether a CNN can reach T2's 0 dB accuracy. That would be an extension, so it needs
   approval first.

## Reproduce

```bash
python -m pytest tests/test_sp03_amp_cnn.py
python kaggle/sp03/build_kernels.py --only gpu-c2amp      # Kaggle GPU kernel (pushed 2026-12-25)
python kaggle/sp03f/build_kernels.py --round amp2x2 --attach run-s12 --hours 4
python -m tools.research.sp03_amp_cnn_analysis            # local, reads the downloaded outputs
```

Outputs are in `artifacts/research/SP03_FOLLOWUP/amplitude_aware_cnn/`: `runs/sp03_c2amp/`
holds the Kaggle output (checkpoints, predictions, logs), and `analysis/` holds
`summary.json`, `four_model_table.csv` and `noise_robustness.png`.
