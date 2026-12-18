# SP01 — What the deployed 4:1 token aggregation does to the MAFAULDA spectrum

**Date:** 2026-12-18 · **Experiment ID:** SP01 · **Status:** software-measured (train + validation; test split not loaded)
**Script:** `tools/research/sp01_aggregation_spectrum.py` · **Results:** `artifacts/research/SP01_20261218/`
**Data-free tests:** `tests/test_sp01_aggregation_theory.py` (6 pass)

No model, weight, quantization constant, golden vector, HLS source, bitstream or
presentation was changed. No model was trained or evaluated. The deployed INT10
input scale and the raw-ADC contract were only read, and their SHA-256 hashes were
checked to be unchanged after the run (`sanity_checks.json`).

---

## 0. Summary

1. **What the deployed aggregation is.** It is a 4-tap moving average sampled every
   4th point. Its response is |H(f)| = |sin(4πf/fs) / (4 sin(πf/fs))|. It is −0.8 dB
   at 3 kHz, −3.7 dB at the new Nyquist (6.25 kHz), −12 dB at 10 kHz, has nulls at
   12.5 and 25 kHz, and has a sidelobe of about −11 to −18 dB between 15 and 23 kHz.
   It is **not an anti-aliasing filter**. A component at f ends up at
   min(f mod 12.5k, 12.5k − f mod 12.5k). The 22–23 kHz band therefore lands at
   **3–2 kHz**, and the measured 22,021 Hz line lands at **2,979 Hz**.
2. **How much energy aggregation removes.** Results are per-window z-scored energy,
   class-balanced, on the train split; validation agrees within the CIs.
   - Removed: 0.9–2% on axial_b2/radial_b2, 4–7% on tachometer/tangential_b2, 25% on
     tangential_b1, **45–48% on axial_b1/radial_b1**, and **90% on the microphone**.
   - Of the energy that remains, the share that is aliased (originally above
     6.25 kHz) is ≤0.3% for b2 channels, 2% for tangential_b1, 6–7% for
     axial_b1/radial_b1, and **30% for the microphone**.
   - Plain `[::4]` decimation keeps 100% of the energy, but 45–49% of the axial/radial
     b1 energy and 93% of the microphone energy is then aliased.
3. **The 22 kHz line is not a bearing-b1 resonance.** The same narrow line
   (22,021 Hz in 91% of files, never outside 22,021–22,168 Hz) is present in **all
   seven sensor channels of every file of every class**. Its magnitude-squared
   coherence with acc_axial_b1 is 0.86–0.99 in every channel, including the
   microphone and the overhang sensors; at 0–5 kHz the same coherence is 0.004–0.33.
   In physical units its RMS does not depend on the class: bearing-vs-rest AUC on
   axial_b1 is 0.50 (train) and 0.42 (validation). The earlier "class-discriminative
   22 kHz resonance" (D017, `FREQUENCY_AUDIT_REPORT.md`) is a ratio effect. A tone of
   roughly constant amplitude is divided by a class-dependent vibration level: the
   0–6.25 kHz RMS on axial_b1 is 1.6–1.9× larger in bearing-fault files than in the other classes, AUC 0.79/0.80.
4. **Aggregation keeps 3.0% of the line's energy and folds it to 2.98 kHz.** There it
   makes up 3–7% of axial_b1 token energy, 2–10% of radial_b1, and 22–30% of the
   microphone tokens. It is 35–66% of axial_b1's 2–3 kHz token band and ≈ all of the
   microphone's.
5. **The information the line's relative level carried survives anyway.** Because
   the z-score is applied before aggregation, the token energy of a channel equals the
   window's in-band energy share, which is a measure of the low-frequency vibration
   level.
   - Bearing-vs-rest AUC of token energy (C): 0.70/0.73 on axial_b1 and 0.78/0.79 on
     radial_b1.
   - The relative 22–23 kHz fraction scores 0.69/0.72 and 0.80/0.81 (direction-adjusted).
   - With a proper anti-aliasing filter (F) the scores are the same.
6. **Class information after aggregation.** A fixed linear probe on log band energies
   (all 8 channels, train → validation) reaches **99.7%** balanced accuracy on C and
   99.7% on the deployed INT10 path D, against 99.9% at full band. The probe is
   saturated, so it shows that spectral class information survives; it cannot rank
   the variants finely. Single channels do lose information:

   | Channel | Full band | C (aggregated) | Ideal in-band reference |
   |---|---|---|---|
   | axial_b1 | 77.8% | 60.0% | 63.8% |
   | tangential_b2 | 94.1% | 87.0% | 87.8% |
   | tangential_b1 | 90.1% | 85.2% | 84.1% |

   Most of the single-channel loss comes from discarding content above 6.25 kHz. Aliasing
   accounts for the smaller part: C is close to the alias-free control F on every channel.
7. **Distortion added by INT10.** SQNR of D against C is 36.5–40.2 dB on the six
   accelerometers (the predicted noise power 9.39·10⁻⁵ σ² matches the measured
   9.40·10⁻⁵), 39 dB on the tachometer and 28.5 dB on the microphone. The microphone
   and tachometer are limited by rare ±511 clipping (2.5·10⁻⁵ and 6.6·10⁻⁶ of codes).
   Round-half-away-from-zero adds a +Δ/8 magnitude bias (+0.4–0.6% token energy;
   measured cross term 0.0020–0.0030 against 0.0020–0.0028 predicted). Class
   separability spectra of D and C coincide, and the probe difference D − C is
   −0.03 pp, 95% CI [−0.13, +0.05].
8. **D017 versus the SEQ=256 adoption.** D017 rejected downsampling to protect a
   22 kHz feature that the deployed aggregation then removes by 97% and partly
   aliases. On the measured evidence, the reason given in D017 does not hold (point 3).
   The later choice is a defensible engineering trade-off, but the switch was never
   recorded against D017. That is a documentation and method gap, not a hidden
   accuracy problem.

---

## 1. Verified implementation (what was analysed)

| Item | Float training path (SEQ=256 model) | Deployed INT10 path (raw-input core) | Earlier host-ingress INT10 path |
|---|---|---|---|
| Window | 1024 samples × 8 ch, stride 1024, 50 kHz (20.48 ms) | same | same |
| Normalization | per-window, per-channel z-score, float32, population σ, ε=1e-8 (`normalize_windows_array`) | on-chip integer z-score from 24-bit ADC codes: integer mean (round half up), exact Σd², `isqrt`, Q20 constant (`onchip_preprocess.preprocess_window`) | float z-score as training |
| Quantization | none | q = sign(d)·round(\|d\|/(s_in σ)), clamp ±511, s_in = 0.028626115 (`integer_config.json`, 20-file train calibration) → ±14.63 σ range, Δ = 0.0286 σ | `np.round` (half-to-even) of x/s_in, clip ±511 |
| Order | z-score → aggregate | z-score+quantize (1024) → aggregate | same as deployed |
| Aggregation | exact mean of 4 (float64 accumulate → float32), `aggregate_mean_float` | integer: s = a+b+c+d; q = sign(s)·((\|s\|+2)>>2), round half away from zero, `aggregate_round_div` (bit-exact with the HLS block) | same as deployed |
| Model input | [256, 8] | [256, 8] codes × s_in | same |

The float and integer paths are **not identical**. They differ in z-score arithmetic
(float32 against integer with Q20 reciprocal), in quantization (Δ = 0.0286 σ, clipping at
14.63 σ), and in the rounding of the divide-by-4. All three differences are measured in §6.

**Splits** (unchanged `split_file_index`, seed 42): train 1,365 files / 333,060 windows
(34/233/349/749 files normal/imbalance/misalignment/bearing), validation 195 files / 47,580
windows (5/33/50/107). The per-class window counts match the SEQ=256 training run exactly
(sanity check). The test split (391 files) was listed only to assert that it was disjoint
from the analysed files, and it was never read.

**Channels** (`src/config.py`): 0 tachometer, 1–3 accelerometer b1 axial/radial/tangential
(underhang), 4–6 accelerometer b2 axial/radial/tangential (overhang), 7 microphone.

**Earlier frequency evidence.** `FREQUENCY_AUDIT_REPORT.md` and
`investigation_summary.json` were computed on raw, unnormalized full files over all 1,951
files. They reported that 86.6/83.2/82.7/3.2% of acc_axial_b1 energy lies in 22–23 kHz for
normal/imbalance/misalignment/bearing. D017 rejected downsampling on that basis. Neither
document used per-window normalization or a file-level split.

## 2. Method

Each window is turned into the requested variants:

| Variant | Definition |
|---|---|
| **A** | raw samples, physical units, 50 kHz |
| **B** | z-scored, 50 kHz |
| **C** | float mean-of-4, 12.5 kHz |
| **D** | deployed raw-core path: 24-bit codes from `raw_input_contract_v1.json` → `preprocess_windows` → `aggregate_round_div`, dequantized by s_in |
| **Di** | host-ingress INT10 path |
| **E** | B[::4] (control) |
| **F** | 345-tap Kaiser FIR, pass 5.5 kHz / stop 6.25 kHz, measured stopband ≤ −81.6 dB, applied zero-phase to the continuous file, normalized with the window's own mean and σ, then [::4] (control) |

- **PSD.** One-sided Hann periodogram per window with the mean removed, averaged over all
  windows of a file. Units are σ²/Hz for B–F and units²/Hz for A. The bin width is
  48.83 Hz for every variant, because 1024 samples at 50 kHz and 256 tokens at 12.5 kHz
  give the same bins, so aggregated and original PSDs share frequency bins in 0–6.25 kHz.
- **Exact alias attribution.** Each z-scored window is split by FFT into its ≤ 6.25 kHz
  and > 6.25 kHz parts. Aggregation is linear, so C = agg(B_low) + agg(B_high) exactly
  (residual ≤ 2.7·10⁻¹⁵); agg(B_high) is the aliased part. The same is done for E and for
  the 22–23 kHz band.
- **Class balance.** Every quantity is computed per file. Class mean = mean over that
  class's files; balanced = mean of the 4 class means. 95% CIs come from a stratified file
  bootstrap (2,000 resamples, seed 42).
- **Discriminability.**
  1. Per-bin class-balanced η² of file-level log-PSD.
  2. Bearing-vs-rest AUC with class-balanced weights for single scalar features.
  3. A fixed linear probe: StandardScaler + LogisticRegression(C=1, balanced classes,
     not tuned). Features are log band energies (B full band: 32 × 781 Hz; others:
     16 × 391 Hz over 0–6.25 kHz) plus log mean square per channel. It is trained on
     every 8th window of each train file (42,315 windows) and evaluated on every 8th
     window of each validation file (6,045 windows).

  Exploration used train; validation is the independent confirmation. No configuration was
  selected on any split.
- **Coherence.** Magnitude-squared coherence of each channel with acc_axial_b1, Hann
  window, averaged over a file's 244 windows (bias floor ≈ 1/244 = 0.004).

## 3. Frequency response and aliasing (theory, verified)

`theory.json`, `fig01_response_and_alias_map.png`

| f (kHz) | 0.5 | 1 | 2 | 3 | 5 | 6.25 | 10 | 12.5 | 15 | 18.75 | 20 | 22 | 22.5 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gain (dB) | −0.02 | −0.09 | −0.35 | −0.79 | −2.28 | −3.70 | −12.0 | −∞ | −14.8 | −11.4 | −12.0 | −15.2 | −16.6 | −18.3 | −24.1 | −∞ |
| power kept | 99.5% | 98.0% | 92.3% | 83.4% | 59.2% | 42.7% | 6.3% | 0 | 3.3% | 7.3% | 6.3% | 3.0% | 2.2% | 1.5% | 0.4% | 0 |
| appears at (kHz) | 0.5 | 1 | 2 | 3 | 5 | 6.25 | 2.5 | 0 | 2.5 | 6.25 | 5 | 3.0 | 2.5 | 2.0 | 1.0 | 0 |

- **Sample rate and bandwidth.** After 4:1 the token rate is 12.5 kHz and the new
  Nyquist is 6.25 kHz. The −3 dB point is 5.69 kHz. For white input the mean passes 25.0%
  of the power. Of what it passes, the part between 6.25 and 25 kHz is aliased: it
  includes the whole 6.25–12.5 kHz transition band (−3.7 to −∞ dB) and the 12.5–25 kHz
  sidelobe (about −11 dB at its peak).
- **The 22–23 kHz band** is attenuated by 15.2–18.3 dB in amplitude, or 2.2% of its
  power on average across the band. The 22,021 Hz line keeps 3.0%. The band aliases to
  3–2 kHz, mirrored: 22 → 3 kHz, 23 → 2 kHz.
- **Plain decimation (E)** has 0 dB gain everywhere, so everything above 6.25 kHz aliases
  at full strength. **The anti-aliasing control (F)** is ≥ 81.6 dB down from 6.25 kHz
  upward and −108 dB at 22–23 kHz.
- **Synthetic validation.** 203 float sinusoids gave a maximum amplitude error against
  the formula of 1.5·10⁻¹²; the alias-frequency fit residual was 3.4·10⁻¹²; the DFT alias
  identity Y[k] = ¼ Σₘ X[k+256m] holds to 1.3·10⁻¹⁴. 174 coherent sinusoids were also
  pushed through the **exact deployed integer path**. Their RMS ratio matches the formula
  to within the INT10 noise bound. That bound is √(Δ²(1/48 + 3/32)) = 0.0097 σ: rounding
  before aggregation contributes Δ²/12 per sample (Δ²/48 after the 4-sample mean), and the
  remainder rounding of the divide-by-4 contributes 3Δ²/32. The alias peaks fall on the
  predicted bins wherever the signal is above that floor.
- **Integer noise floor.** Components attenuated by more than about −40 dB relative to
  the window RMS fall below the INT10 floor. At 24.95 kHz the integer 4-sum cancels
  exactly, and the deployed output is identically 0.

## 4. Dataset results

### 4.1 Energy removed and aliased

`energy_retention.csv`, `alias_fraction.csv`, `fig05`, `fig06`. Class-balanced train
values; validation in brackets.

| channel | kept by C (deployed) | kept by D (INT10) | ideal share ≤ 6.25 kHz | kept by F | aliased share of C tokens | aliased share of E tokens |
|---|---|---|---|---|---|---|
| tachometer | 95.6% [95.4] | 96.0% | 95.6% | 95.9% | 0.3% | 4.5% |
| axial_b1 | **52.5%** [51.9] | 53.0% | 52.0% | 51.8% | **6.4%** [6.8] | **48.0%** |
| radial_b1 | **54.9%** [51.4] | 55.3% | 54.6% | 54.2% | **6.0%** [7.0] | **45.4%** |
| tangential_b1 | 75.4% [73.8] | 75.9% | 87.4% | 86.5% | 1.9% | 12.6% |
| axial_b2 | 99.1% [99.1] | 99.7% | 99.3% | 99.3% | 0.1% | 0.8% |
| radial_b2 | 97.9% [97.9] | 98.5% | 98.7% | 98.6% | 0.2% | 1.4% |
| tangential_b2 | 93.1% [92.5] | 93.6% | 96.4% | 96.4% | 0.3% | 3.7% |
| microphone | **9.8%** [9.8] | 9.7% | 7.2% | 7.2% | **30.5%** [30.4] | **92.8%** |

Per class, axial_b1 keeps 41/55/47/67% (normal/imbalance/misalignment/bearing) and
radial_b1 keeps 37/66/40/76%. Non-bearing classes lose more because their z-scored windows
contain a larger high-frequency share; this class dependence is analysed in §4.3.

tangential_b1 and tangential_b2 lose more under C than under F. The extra loss is the
in-band droop of the mean filter, −0.8 to −3.7 dB at 3–6.25 kHz, not aliasing.

Cross terms between the in-band and aliased parts are ≤ 0.3% of token energy, so the
energy split is additive.

### 4.2 The 22–23 kHz band

`results.json → band22`, `fig04_variants_*`

| (train, class means) | normal | imbal. | misal. | bearing |
|---|---|---|---|---|
| axial_b1: 22–23 kHz share of the z-scored window | 53.7% | 40.8% | 45.5% | 28.6% |
| radial_b1 | 59.6% | 31.3% | 52.0% | 19.3% |
| microphone | 84.1% | 78.0% | 80.5% | 83.0% |
| band energy kept by C (all channels) | 2.9–3.0% | ← same | ← same | ← same |
| axial_b1: share of C token energy that is this band | 7.2% | 5.1% | 5.8% | 3.2% |
| microphone: same | 27.6% | 22.4% | 23.8% | 29.5% |
| axial_b1: share of the 2–3 kHz token band that is aliased 22–23 kHz | 62% | 58% | 58% | 38% |
| same under plain decimation E | 97% | 96% | 96% | 79% |

Validation reproduces every row within a few points.

**Answer to "eliminated, attenuated, or aliased?"** All three, in measurable
proportions. About 97% of the band's energy is removed. The remaining 3% is folded to
2.98 kHz, where it is mixed with genuine 2–3 kHz vibration: it is the majority of that
band on axial_b1 for non-bearing classes. Fig. 4 shows the aliased peak directly. It is
strong under E, attenuated under C and D, and absent under F.

### 4.3 What the 22 kHz line actually is

`line_22k`, `line_22k_physical`, `fig10_coherence_vs_axial_b1.png`

- **Frequency.** The peak in 21.5–23 kHz sits on the same FFT bin (22,021 Hz, ±1 bin) as
  in axial_b1 in **100%** of files for channels 1–7. For axial_b1 itself it is 22,021 Hz
  in 1,245 of 1,365 train files and in 178 of 195 validation files, and it never lies
  outside 22,021–22,168 Hz.
- **Prominence over the 20–25 kHz median.** 31–35 dB on axial/radial_b1 and the
  microphone, 14–29 dB on the other accelerometers, about 5 dB on the tachometer.
  It is similar across all four classes, bearing faults included.
- **Coherence with axial_b1 at the line** (train medians; validation equal within 0.02):

  | Channel | Coherence |
  |---|---|
  | radial_b1 | 0.98–0.99 |
  | tangential_b1 | 0.97–0.99 |
  | axial_b2 | 0.86–0.96 |
  | radial_b2 | 0.92–0.95 |
  | tangential_b2 | 0.97–0.98 |
  | microphone | 0.99 |
  | tachometer | 0.13 |

  Over 0–5 kHz the same pairs have coherence 0.004–0.33. The microphone and tangential
  channels are also partly coherent with axial_b1 across a broad 19–25 kHz band, not only
  at the line.
- **Absolute amplitude** (variant A, physical units, medians):

  | | normal | imbalance | misalignment | bearing |
  |---|---|---|---|---|
  | axial_b1 line RMS | 0.63 | 0.53 | 0.56 | 0.60 |
  | axial_b1 0–6.25 kHz RMS | 0.46 | 0.53 | 0.47 | 0.86 |

  Bearing-vs-rest AUC (train/validation): line RMS 0.50/0.42, 0–6.25 kHz RMS 0.79/0.80,
  line/low ratio 0.31/0.28, i.e. 0.69/0.72 with the direction reversed.

**Measured conclusion.** One narrow tone, with a near-identical frequency and phase-locked
across physically separate accelerometers on two bearing housings and an acoustic
microphone, is present in every recording. Its absolute amplitude carries no
bearing-vs-rest information. Its high relative share in non-bearing z-scored windows
arises only because those windows have less low-frequency vibration.

**Hypothesis, not proven.** The common source is either electrical or acquisition-chain
interference, for example crosstalk from a converter, switching supply or sampling clock,
or a rig-wide mechanical or acoustic tone strong enough to dominate every sensor. The data
cannot separate the two. MAFAULDA's documentation or a recording with the motor off would
settle it.

Either way, the earlier wording "structural resonance, damped in bearing faults" is not
supported: in physical units the line is not damped in bearing-fault files.

### 4.4 Is class information still there after aggregation?

`fig07`, `fig08`, `probe_val_metrics.csv`, `auc_bearing_vs_rest`

- **Per-frequency separability (η²).** In-band η² of C equals in-band η² of B for every
  channel (balanced means within ±0.02, train and validation). What is lost is
  separability above 6.25 kHz. On axial_b1 the mean η² is 0.25 above 6.25 kHz against
  0.06 below, and it is spread over 10–25 kHz. **At the line itself η² dips**, which
  agrees with §4.3: the line is not the discriminative part. The microphone's η² profile
  does not reproduce between train and validation (r = 0.07 for B, −0.09 for C), so its
  spectral class differences are unstable at file level.
- **Scalar features, bearing-vs-rest AUC (train/validation).**

  | Feature | axial_b1 | radial_b1 |
  |---|---|---|
  | Relative 22–23 kHz fraction (B), direction-adjusted | 0.69/0.72 | 0.80/0.81 |
  | Token energy after aggregation (C) | 0.70/0.73 | 0.78/0.79 |
  | Token energy after anti-aliasing (F) | 0.70/0.73 | 0.80/0.80 |
  | 2–3 kHz token band (C) | 0.51/0.56 | 0.70/0.69 |

  The information that relative 22 kHz content carried, namely how much low-frequency
  vibration the window has relative to the line and high-frequency floor, is passed on
  through **token energy**, because the z-score is applied first. It does not need the
  alias, and a proper anti-aliasing filter keeps it equally well.
- **Linear probe, validation balanced accuracy** (95% file-bootstrap CI):

  | B full 0–25 kHz | B 0–6.25 kHz (ideal) | **C** | **D (deployed)** | E | F |
  |---|---|---|---|---|---|
  | 99.93% [99.80, 100] | 99.49% [98.83, 99.90] | **99.70%** [99.38, 99.95] | **99.67%** [99.34, 99.91] | 99.63% [99.30, 99.88] | 99.29% [98.67, 99.82] |

  Paired differences: C − B_full −0.22 pp [−0.57, +0.05]; C − F +0.41 pp [+0.06, +0.77];
  D − C −0.03 pp [−0.13, +0.05]. File-level majority vote is 100% for every variant.

  C beating F by 0.4 pp suggests that the aliased content or the slightly wider passband
  adds a little linearly usable information. The effect is small and the probe is near
  ceiling.

  Single-channel probe (validation balanced accuracy):

  | Channel | B full | ideal in-band | C | D | E | F |
  |---|---|---|---|---|---|---|
  | axial_b1 | 77.8 | 63.8 | 60.0 | 59.6 | 53.8 | 63.2 |
  | radial_b1 | 82.2 | 82.7 | 81.0 | 80.9 | 74.6 | 80.2 |
  | tangential_b1 | 90.1 | 84.1 | 85.2 | 85.2 | 84.6 | 84.2 |
  | axial_b2 | 81.2 | 79.5 | 77.5 | 76.4 | 76.7 | 78.8 |
  | radial_b2 | 48.2 | 47.4 | 46.3 | 46.6 | 46.1 | 46.4 |
  | tangential_b2 | 94.1 | 87.8 | 87.0 | 87.1 | 84.7 | 87.8 |
  | microphone | 49.2 | 45.8 | 48.1 | 48.7 | 46.5 | 45.9 |
  | tachometer | 32.2 | 33.4 | 30.8 | 29.6 | 26.6 | 31.0 |

  Single channels lose up to 18 pp (axial_b1), but the 8 channels are redundant enough
  that the combined probe loses ≤ 0.3 pp.

## 5. Averaging versus simple decimation versus anti-aliasing

| Property | C/D mean-of-4 | E [::4] | F 80 dB AA + [::4] |
|---|---|---|---|
| 22–23 kHz energy kept (aliased to 2–3 kHz) | 3.0% | 100% | ≤ 10⁻¹⁰ |
| Aliased share of tokens (axial_b1 / microphone) | 6.4% / 30.5% | 48% / 93% | ≈ 0 |
| In-band droop at 3 / 5 / 6.25 kHz | −0.8 / −2.3 / −3.7 dB | 0 | 0 (pass to 5.5 kHz) |
| Linear probe, validation (8 ch) | 99.70% | 99.63% | 99.29% |
| axial_b1 single-channel probe | 60.0% | 53.8% | 63.2% |
| Hardware cost | 3 adds + shift per token-channel (deployed) | none | about 345 MACs per output sample per channel at 12.5 kHz, roughly 34.5 M MAC/s for 8 channels; a polyphase or half-band cascade would cut this |

The mean filter sits between the two controls. It suppresses most aliasing that plain
decimation would cause, at a fraction of the cost of a real anti-aliasing filter. In
exchange it has in-band droop and residual aliasing, concentrated on the microphone and
the b1 radial and axial channels.

## 6. INT10 distortion

`quantization_sqnr.csv`, `fig09_int10_error_spectrum.png`

**Error against float.** Class-balanced SQNR of D against C (train; validation within
0.4 dB):

| Channel | SQNR |
|---|---|
| tachometer | 39.0 dB |
| axial_b1 | 36.6 dB |
| radial_b1 | 36.9 dB |
| tangential_b1 | 39.0 dB |
| axial_b2 | 40.2 dB |
| radial_b2 | 40.2 dB |
| tangential_b2 | 40.0 dB |
| microphone | 28.5 dB |

- Before aggregation the SQNR is 41.66 dB, exactly 10·log₁₀(12/Δ²), on all
  non-clipping channels.
- The measured error power after aggregation is 9.40·10⁻⁵ σ², against 9.39·10⁻⁵ σ²
  predicted. It is white over 0–6.25 kHz at about 1.5·10⁻⁸ σ²/Hz.
- axial_b1 and radial_b1 have lower SQNR only because their token energy is about 0.5 σ²
  after aggregation.

**Clipping (±511 codes = ±14.63 σ).** The microphone clips on 2.5·10⁻⁵ of codes, in 111
of 1,365 train files; the worst file reaches 8.5 dB SQNR and |D−C| ≤ 4.3 σ on clipped
tokens. The tachometer's narrow pulses clip on 6.6·10⁻⁶ of codes, in 625 files. The
accelerometers clip on ≤ 4·10⁻⁸.

**Systematic bias.** Round-half-away-from-zero in the divide-by-4 adds +Δ/8 along the
token's sign. The measured signal-error cross term is 0.0020–0.0030 σ², against
(Δ/8)·√(2/π)·rms = 0.0020–0.0028 predicted. This makes D's token energy 0.4–0.6% higher
than C's. The effect is harmless, but it is a property of the integer contract worth one
sentence in any paper.

**On-chip versus host INT10.** On-chip integer z-score and host float z-score give
identical SQNR. They produce different tokens in ≤ 0.23% of positions on the microphone
and ≤ 0.09% elsewhere.

**Discriminability.** The η² profiles of D and C overlap; the largest difference is at
radial_b2 above 5 kHz, where the signal approaches the quantization floor. Probe D − C is
−0.03 pp. **INT10 adds no measurable loss of spectral class information beyond aggregation.**

## 7. Can this explain the existing accuracy?

The following are previously reported numbers, cited from their evidence files. The test
split was not used for any choice here.

| | F_1layer SEQ=1024 float | F_1layer SEQ=256 pool4 float | SEQ=256 INT10 (export scales) |
|---|---|---|---|
| test accuracy | 97.55% | 97.65% | 97.77% |
| test per-class recall N/I/M/B | 99.0 / 98.1 / 97.7 / 97.2 | **87.3** / 98.2 / 99.1 / 97.3 | — |
| test balanced accuracy | 98.0% | **95.5%** | — |
| validation per-class N/I/M/B | 98.9 / 99.3 / 97.7 / 98.2 | **90.3** / 99.6 / 99.6 / 97.1 | — |
| validation balanced accuracy | 98.5% | **96.6%** | — |

Sources: `experiment_design.md` and `artifacts/runs/f1_1layer/results/metrics.json` for
SEQ=1024; `kaggle_v3/seq256_pool4/summary.json` and `scratch/history.json` for SEQ=256;
`consolidated_results_20261022.md` row C for INT10.

**Measured and consistent with high accuracy.**
- The eight channels jointly keep class information after aggregation (probe 99.7% for
  C and D).
- The channels the model loses most on, the b1 radial and axial channels and the
  microphone, are partly redundant with the low-frequency b2 channels, which aggregation
  barely touches.
- Because the z-score comes first, aggregation turns the window's high-frequency share
  into token energy, which is itself discriminative.

**Not explained, and hidden by overall accuracy.** The SEQ=256 model's **normal-class
recall dropped** by 8.6 pp on validation and 11.7 pp on test, and class-balanced accuracy
fell by 1.9 pp (validation) and 2.5 pp (test).
- The spectral probe keeps normal recall at 99.4% after aggregation, so a lack of linearly
  available spectral information does not explain the drop.
- The two models also differ in training run and epoch selection, and normal is the
  smallest class: 34 train files and 5 validation files.

Attributing this drop to aggregation requires a controlled experiment (§9), not spectra.

**Caution on feature reliance.** None of these spectral results shows which features the
Transformer uses. The probe measures linear availability of band-energy information only.

## 8. D017 versus aggregation: trade-off or inconsistency?

**D017 (2026-08-19).** "Downsampling … would destroy that 22 kHz feature. Keeping 22 kHz
needs Nyquist ≥ 44 kHz … no safe downsampling for the full-channel model."

**What SEQ=256 does.** It keeps 3% of that band's energy and folds it to 2–3 kHz, which
is exactly the outcome D017 called unacceptable. It was adopted for real-time throughput,
with validation macro-F1 used to pick warm-start versus scratch, and the decision log has
**no entry** recording the switch or revisiting D017.

**Assessment.**
- **The reasoning in D017 does not hold up on the measured evidence.** Its premise was a
  class-discriminative bearing-b1 resonance. The line is common to all sensors, its
  absolute level does not separate the classes, and the information its relative level
  carried is preserved through token energy.
- **Adopting aggregation is a defensible engineering trade-off.** The cost is measured:
  45–48% of b1 radial and axial energy and 90% of microphone energy is removed, and 6–30%
  of what remains is aliased. The benefit is real-time inference on the Z-7020. Overall
  accuracy is unchanged, and the combined spectral information is unchanged within about
  0.3 pp.
- **There is a method inconsistency.** The project rejected one 4:1 rate reduction and
  later adopted another, more aliasing-prone one, without recording why the earlier
  argument no longer applied. The class-balanced cost (normal recall) was not reported at
  adoption either.

**How to describe it.** "We initially kept 50 kHz because of an apparently discriminative
22 kHz component. A later file-level analysis (SP01) showed this component is a common,
class-independent line whose apparent discriminativeness came from normalization. The
4:1 aggregation adopted for real-time operation is therefore an engineering trade-off
with a measured spectral cost, not a contradiction of the evidence."

**Recommendation (not applied).** Add a decision-log entry D019 recording the SEQ=256
aggregation, superseding D017's rationale and citing SP01.

## 9. Recommended future paper experiments

These are not run here, and each needs its own preregistration. All use train and
validation for selection and a single final test.

1. **Controlled aggregation ablation.** Retrain F_1layer with the same seed, schedule and
   selection rule at SEQ=1024 against SEQ=256 in variants C, E and F, with several seeds.
   This separates the effect of aggregation from run-to-run variance, especially for
   normal recall.
2. **Line-removed control.** Notch 21.9–22.25 kHz in every channel before the z-score
   (train only, then evaluate) and measure the accuracy change. This tests directly
   whether the model depends on the common line.
3. **Amplitude-information test.** Feed the per-window σ that the z-score discards as an
   extra token or feature. If the line acts as an implicit amplitude reference, explicit σ
   should make it redundant.
4. **Cheap integer anti-aliasing in hardware.** Compare a CIC²/half-band integer
   decimator against the 4-tap mean on LUT/DSP, latency and accuracy. The 4-tap mean is
   already a first-order CIC; a second order roughly doubles stopband attenuation at about
   the same logic cost.
5. **Per-channel rates.** The b2 channels lose ≤ 2% even at 12.5 kHz, while the b1
   channels and the microphone carry broadband high-frequency separability. A mixed-rate
   tokenization is a principled FPGA-aware design.
6. **Source of the line.** Check MAFAULDA acquisition documentation or contact the
   authors, and analyse inter-channel phase at the line, to classify it as electrical or
   acoustic. This affects every MAFAULDA paper that uses high-frequency content.
7. **Microphone generalization.** Its η² does not reproduce between train and validation.
   Test a microphone-ablated model.

## 10. Limitations

- Only train and validation splits; the test split was never loaded (by design).
  Validation has **only 5 normal files**, so normal-class validation statistics have
  wide CIs.
- The PSD is a Hann periodogram per 20.48 ms window. The 2–3 kHz band-share ratios mix
  that estimator with time-domain mean squares, so some reported shares exceed 100%
  slightly (up to 109%). They should be read as "≈ all".
- The probe is linear on band energies. It cannot capture the temporal or phase structure
  that a Transformer can use, it is near ceiling, and its single-channel figures are point
  estimates without CIs.
- The source of the 22 kHz line is not identified; §4.3 gives a hypothesis.
- Control F filters the continuous file, so its first and last windows are affected by
  reflect padding (2 of 244 windows per file).
- SEQ=1024 and SEQ=256 model metrics in §7 are pre-existing and come from separately
  trained models; they are not a controlled comparison.

## 11. Reproduction

From the repository root on the PC, with Python 3.12 and `requirements.txt`. Peak memory is
about 0.8 GB per worker; with 9 workers the extraction takes about 15 minutes. Data:
`data/raw/mafaulda`.

```bash
python -m pytest tests/test_sp01_aggregation_theory.py -q
python -m tools.research.sp01_aggregation_spectrum theory  --out artifacts/research/SP01_20261218
python -m tools.research.sp01_aggregation_spectrum extract --split train --workers 9 --cache D:/fpga_cache/sp01
python -m tools.research.sp01_aggregation_spectrum extract --split val   --workers 9 --cache D:/fpga_cache/sp01
python -m tools.research.sp01_aggregation_spectrum analyze --cache D:/fpga_cache/sp01 --out artifacts/research/SP01_20261218
```

- Seed 42 is used for the split, the synthetic phases and the bootstrap. There are 2,000
  bootstrap resamples.
- Provenance is in `experiment_config.json`: git HEAD f9720eb at run time, the SHA-256 of
  the five protected or reference files, and library versions.
- `sanity_checks.json` holds 26 pass/fail checks, all passing (`ALL_BOOLEAN_CHECKS_PASS: true`), plus 18 recorded diagnostic values.
- The per-file feature cache (`D:/fpga_cache/sp01`, 334 MB) is not in the repository and
  is regenerated by `extract`.
