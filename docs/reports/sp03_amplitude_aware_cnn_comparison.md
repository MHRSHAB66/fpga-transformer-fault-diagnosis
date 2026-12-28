# SP03 quick experiment: amplitude-aware CNN vs. Transformer

Branch `research/sp03-followup-attention-audit` · 2026-12-26, updated 2026-12-28 · validation data only (the
original held-out test split was not read) · no HLS / Vivado / board work.

**Question.** In SP03, T2 (the amplitude-aware Transformer) was the most noise-robust model
trained on clean data. Does that come from the Transformer architecture or from the 8 extra
amplitude features? SP03 compared T2 against a CNN that never saw amplitude, so it could not
tell these apart. This experiment adds the missing cell, C2, to make a 2×2 design.

| | tokens only | tokens + 8 standardized ln σ |
|---|---|---|
| **Transformer** (SEQ=256, d=32, 4 heads, 1 layer) | T1 | T2 |
| **CNN** (SP03 N1) | C1 | **C2 (new)** |

**Status: complete.**
- **Original SP03 protocol (§3):** 3 seeds, plus 3 generalization hold-outs at seed 42.
- **Corrected protocol `random_p2` (§6):** 3 seeds, plus the `bear35` / `imb35` confound
  hold-outs at seed 42.

The two protocols are reported in separate tables and never mixed.

## 1. Summary

All values are balanced accuracy, mean of 3 seeds. Neither model family was trained with
noise or gain augmentation.

| At 0 dB white noise | Original SP03 protocol | Corrected protocol (`random_p2`) |
|---|---|---|
| T1 / T2 / C1 / C2 (%) | 61.9 / **77.4** / 53.1 / 53.3 | 63.3 / **83.1** / 54.8 / 61.4 |
| Amplitude, Transformer: T2 − T1 (pp) | **+15.4** (+18.9, +17.3, +10.1) | **+19.8** (+21.8, +21.2, +16.4) |
| Amplitude, CNN: C2 − C1 (pp) | +0.2 (−4.0, −2.3, +6.8) | +6.7 (+0.2, +11.2, +8.5) |
| Architecture, with amplitude: T2 − C2 (pp) | **+24.1** (+23.8, +33.3, +15.2) | **+21.7** (+30.4, +26.7, +8.0) |
| Interaction (T2 − T1) − (C2 − C1) (pp) | +15.3 (+22.8, +19.6, +3.3) | +13.2 (+21.6, +10.0, +7.9) |

Per-seed values are in brackets, in seed order 42 / 1 / 2.

1. **Clean data: amplitude only helps the Transformer, because T1 underfits.** T2 − T1 =
   +1.6 pp (original protocol) and +2.0 pp (corrected), with the same sign in every seed.
   The CNN is at 100 %, so C2 − C1 = 0.0 pp. With amplitude, the two architectures are
   nearly equal (T2 − C2 = −0.2 pp and −0.6 pp; C2 is slightly better).
2. **At 0 dB, T2 beats C2 in all 6 trained comparisons (3 seeds × 2 protocols).** The mean
   advantage is +24.1 pp (original) and +21.7 pp (corrected). The per-seed recording-level
   95 % CI excludes 0 in 5 of the 6 cases. The exception is corrected-protocol seed 2:
   +8.0 pp, CI [−2.0, 19.3].
3. **Amplitude helps the CNN much less than the Transformer.** In the original protocol,
   C2 − C1 at 0 dB is null on average with mixed signs. In the corrected protocol it is
   +6.7 pp with a consistent sign (CI excludes 0 for seeds 1 and 2, not for seed 42). In
   both protocols it is far smaller than T2 − T1 (+15.4 / +19.8 pp).
4. **So T2's noise robustness comes mainly from an amplitude × architecture interaction.**
   The interaction at 0 dB is positive in all 6 cases. Its per-seed CI excludes 0 in 5 of 6
   (all three corrected-protocol seeds; original seed 2 is +3.3, CI [−1.1, 7.6]). Without
   amplitude the architecture gap at 0 dB is smaller and less consistent (T1 − C1 = +8.8 /
   +8.5 pp, with single seeds not significant in each protocol).
5. **The CNN barely relies on amplitude; the Transformer relies on it heavily.** C2 stays
   almost gain-invariant: worst gain scenario 99.1 ± 0.5 % (SP03 suite) and 99.4 ± 0.3 %
   (follow-up suite). T2 does not: 61.6 ± 9.6 % and 70.1 ± 2.2 %. T2's noise robustness and
   its gain sensitivity are two sides of the same reliance on ln σ.
6. **Generalization (seed 42, one run each) favours C2.**
   - Unseen highest severity: C2 94.8 %, T2 92.5 %, C1 91.1 %, T1 77.7 %.
   - `bear35` (bearing recordings with 35 g added mass, the audit's confound): bearing
     recall C2 87.2 %, T2 81.3 %, C1 70.4 %, T1 48.8 %.
   - `imb35`: all four models are within 66–75 %.
   - These are single runs and show direction only.

**Interpretation.** The results do **not** show that attention extracts more noise-robust
features. Across both protocols, the evidence is about which features each model relies on.
- T1 does not fit the tokens perfectly (about 98 % clean), so when amplitude is available
  the Transformer leans on it.
- White noise at 0 dB raises every channel's ln σ by the same amount (about +0.35, a
  factor √2). A model that relies on amplitude therefore degrades slowly under noise but is
  sensitive to channel gains.
- The CNN fits the tokens perfectly before amplitude matters, so it keeps relying on token
  shape. White noise destroys token shape, and the CNN stays gain-invariant.
- This mechanism is a hypothesis consistent with the noise and gain results, not something
  this experiment proves. A direct test is in §7.

For the project this changes nothing in the deployed path. The noise advantage of T2 comes
with gain sensitivity, and noise-augmented training already gives other models better 0 dB
accuracy (SP03: GBDT-spec_amp + noise 96.9 %, CNN + noise 96.4 %).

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
- Corrected protocol, one worker per GPU: kernel `fpga-fault-sp03f-run-amp2x2` (seed 42 +
  `bear35` / `imb35`, 12 jobs) took 77 min, and `fpga-fault-sp03f-run-amp2x2s` (seeds 1
  and 2, 8 jobs) took 73 min.
- **Total for the experiment: about 3 h of 2 × T4 session time.**

## 5. What this does and does not show

- **Shown (3 seeds in each protocol):** giving a CNN the same amplitude features does not
  reproduce T2's noise robustness. T2's 0 dB advantage over C2 has the same sign in all 6
  seed × protocol cases, although its size varies (+8 to +33 pp). Amplitude helps the CNN
  little (null in the original protocol, +6.7 pp in the corrected one) and the
  Transformer a lot (+15 to +20 pp).
- **Not shown:** that the Transformer is the better architecture. Clean accuracy, gain
  robustness, cost and the hold-out results all favour C2 or tie. The 0 dB advantage comes
  together with T2's strong gain sensitivity, and noise-augmented training already gives
  other models better 0 dB numbers (SP03: GBDT-spec_amp + noise 96.9 %, CNN + noise 96.4 %).
- **Caveats:**
  - In the original protocol, checkpoints are selected on the reported set (fixed by the
    corrected protocol, which gives the same conclusions).
  - Only 5 Normal recordings.
  - The bootstrap CIs cover recording sampling, not training variance.
  - Hold-outs are single runs.
  - Only one way of feeding amplitude (late fusion after pooling) was tested.

## 6. Corrected protocol (`random_p2`) and confound hold-outs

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

### 6.1 Clean and noise, seed 42 (balanced accuracy %)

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

### 6.2 Effects, seed 42 (pp, paired recording-level 95 % CI)

| Contrast | clean | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|
| T2 − T1 | +1.6 [1.0, 2.4] | +20.5 [18.3, 22.8] | **+21.8 [14.3, 29.2]** | +32.2 [28.4, 36.1] |
| C2 − C1 | 0.0 [0.0, 0.1] | +3.7 [2.5, 5.0] | **+0.2 [−1.6, 2.0]** | −2.2 [−3.5, −0.9] |
| T1 − C1 | −1.8 [−2.7, −1.2] | −11.4 [−16.3, −6.2] | +8.8 [5.0, 12.3] | −0.5 [−2.2, 1.4] |
| T2 − C2 | −0.2 [−0.4, −0.1] | +5.5 [1.6, 11.5] | **+30.4 [20.5, 39.4]** | +33.9 [30.1, 37.7] |
| Interaction | +1.5 [1.0, 2.3] | +16.9 [14.0, 19.7] | **+21.6 [13.1, 29.7]** | +34.4 [30.2, 38.3] |

### 6.3 Gain, seed 42 (follow-up suite, 14 scenarios)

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

### 6.5 Three-seed confirmation (`random_p2`, seeds 42 / 1 / 2)

- **Kernel:** `fpga-fault-sp03f-run-amp2x2s`, 8 jobs (all four models trained for seeds 1
  and 2), 73 min wall time on 2 × T4.
- **Training time:** per job 10.5–21.2 min; best epochs 15–46.
- **Seed 42** uses the §6.1–6.3 runs.

Balanced accuracy %, mean ± sd over 3 seeds:

| Model | clean | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|
| T1 | 97.4 ± 1.8 | 92.7 ± 3.9 | 77.7 ± 3.2 | 63.3 ± 0.9 | 43.1 ± 2.9 |
| T2 | 99.4 ± 0.6 | 99.2 ± 0.7 | 97.4 ± 1.1 | **83.1 ± 2.1** | 66.9 ± 9.0 |
| C1 | 100.0 ± 0.0 | 98.9 ± 0.7 | 86.1 ± 9.6 | 54.8 ± 9.2 | 39.3 ± 3.5 |
| C2 | 100.0 ± 0.0 | 99.8 ± 0.1 | 94.3 ± 2.8 | **61.4 ± 9.9** | 43.8 ± 5.0 |

Clean and 0 dB details (3-seed mean, %):

| Model | Condition | Accuracy | Macro-F1 | Normal | Imbalance | Misalign. | Bearing | Normal false-alarm |
|---|---|---|---|---|---|---|---|---|
| T1 | clean | 97.92 | 96.13 | 94.0 | 99.8 | 98.7 | 97.2 | 6.01 |
| T2 | clean | 99.67 | 99.46 | 98.3 | 99.9 | 99.7 | 99.6 | 1.69 |
| C1 | clean | 99.98 | 99.97 | 99.9 | 100.0 | 100.0 | 100.0 | 0.08 |
| C2 | clean | 99.99 | 99.99 | 100.0 | 100.0 | 100.0 | 100.0 | 0.00 |
| T1 | 0 dB | 85.21 | 62.80 | 0.4 | 68.3 | 94.5 | 90.0 | 99.62 |
| T2 | 0 dB | 94.28 | 86.33 | 48.0 | 91.2 | 97.3 | 96.0 | 52.02 |
| C1 | 0 dB | 79.66 | 55.37 | 20.1 | 9.9 | 90.0 | 99.1 | 79.95 |
| C2 | 0 dB | 83.66 | 63.33 | 23.2 | 28.9 | 96.1 | 97.5 | 76.83 |

Effects at 0 dB (pp), per seed with its paired recording-level 95 % CI:

| Contrast | seed 42 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| T2 − T1 | +21.8 [14.3, 29.2] | +21.2 [13.4, 29.2] | +16.4 [8.3, 24.6] | **+19.8** |
| C2 − C1 | +0.2 [−1.6, 2.0] | +11.2 [8.6, 14.0] | +8.5 [4.6, 12.3] | +6.7 |
| T1 − C1 | +8.8 [5.0, 12.3] | +16.7 [13.2, 20.1] | +0.1 [−5.0, 5.7] | +8.5 |
| T2 − C2 | +30.4 [20.5, 39.4] | +26.7 [18.8, 34.3] | +8.0 [−2.0, 19.3] | **+21.7** |
| Interaction | +21.6 [13.1, 29.7] | +10.0 [1.1, 18.5] | +7.9 [1.1, 15.3] | **+13.2** |

Gain (follow-up suite, 3 seeds): T2 worst 70.1 ± 2.2 %, common gain minimum 81.4 ± 3.8 %.
C2 worst 99.4 ± 0.3 %, common gain minimum 99.5 ± 0.2 %.

As in the original protocol, the T2 − C2 gap at 0 dB varies a lot between seeds (+8.0 to
+30.4 pp). The sign is stable; the size is not.

### 6.6 Corrected vs. original protocol

The corrected protocol reproduces every qualitative finding of §3, with one nuance:
- **Same as §3:**
  - amplitude helps the Transformer on clean data and under noise;
  - T2 − C2 at 0 dB is large and positive in every seed;
  - the interaction is positive in every seed;
  - C2 is gain-invariant and T2 is not.
- **Nuance:** in the corrected protocol amplitude gives the CNN a small consistent benefit
  under noise (+6.7 pp at 0 dB, +8.2 pp at 5 dB), whereas in §3 it was null on average. It
  is still about a third of the Transformer's benefit.
- **Absolute level:** T2 at 0 dB is somewhat higher here (83.1 vs 77.4 %). This uses a
  different selection set and noise generator, so the two numbers should not be compared
  directly.

## 7. Suggested next steps (not started, need approval)

1. Done: seeds 1 and 2 under `random_p2` (§6.5).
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
python kaggle/sp03f/build_kernels.py --round amp2x2s --attach run-amp2x2 --hours 3
python -m tools.research.sp03_amp_cnn_analysis            # local, reads the downloaded outputs
```

Outputs are in `artifacts/research/SP03_FOLLOWUP/amplitude_aware_cnn/`: `runs/sp03_c2amp/`
holds the Kaggle output (checkpoints, predictions, logs), and `analysis/` holds
`summary.json`, `four_model_table.csv` and `noise_robustness.png`.
