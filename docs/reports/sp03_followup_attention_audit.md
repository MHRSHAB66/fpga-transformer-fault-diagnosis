# SP03 follow-up: independent model-comparison audit, fairness review and attention-ablation plan

**Date:** 2026-12-25 · **Branch:** `research/sp03-followup-attention-audit` (from
`research/sp03-model-comparison` a3b4e76; `main` untouched) · **Status:** INTERIM.
Phase A (audit) is done locally, with no training. Phases B–G are planned and wait for approval
of the GPU budget (§5). **The 391 original test recordings were not loaded.** Only their raw-file
SHA-256 digests were computed, to look for duplicates.

| | |
|---|---|
| Code | `tools/research/sp03f_audit.py` (split / metrics / curves / hashes), `tools/research/sp03f_reeval.py` (checkpoint re-evaluation, controls, perturbations), `tools/research/sp03f_models.py` (model zoo + analytic cost counter) |
| Tests | `tests/test_sp03f_models.py` (5 pass: the zoo's default Transformer **is** the deployed T1, and `CNN:N1` **is** SP03 N1, both bit-identical after a `state_dict` load) |
| Results | `artifacts/research/SP03_FOLLOWUP/` (`audit/`, `manifests/`, `hardware/`, `experiment_ledger.json`) |
| Reused | every SP03 run (`artifacts/research/SP03_20261218/runs/`), SP01 and SP02 evidence |

Nothing deployed was modified.

---

## 0. Short answer so far

**The near-perfect CNN result is a correct measurement.** It is not a bug or a leak. But it
measures an easy protocol.

| Check | Result |
|---|---|
| Recordings shared between splits | **None.** Train, validation and test are recording-disjoint, with no byte-identical files among the 1,951 CSVs. |
| Labels | Correct. The project's index agrees with an independent folder → class rule for every file and every SP03 cache. |
| Stored metrics | All 150 job/part metrics recompute exactly from the saved predictions. |
| Independent re-evaluation | Five SP03 checkpoints, re-run on validation tokens rebuilt by the project's main data path, reproduce **100%** of the stored predictions (logit difference ≤ 6·10⁻⁵). |
| Negative controls | Zero / constant / random input, untrained networks and shuffled labels all give balanced accuracy 0.246–0.251 (chance is 0.25). |
| Metadata exposure | None. The inputs contain no file id, label, speed or severity. |

The weaknesses are in the **protocol** and the **training fairness**, not in the code:

1. **Every validation recording has a sibling setup in training.** All 195 validation recordings
   share their exact fault setup (class, sub-type, severity) with training recordings, at a
   median rotation-speed gap of **1.0 Hz** (max 2.7 Hz). The random file split measures
   interpolation between neighbouring speeds of setups already seen. At recording level
   (majority vote) **every** T1, T2, T3 and CNN model scores 100% on it. The 1.85 pp gap
   between CNN and T1 is a window-level difference only.
2. **T1 underfits.** At stop, T1 reaches 98.4% *training* accuracy (3 seeds). The CNN reaches
   99.9% and the amplitude-aware T2 99.6%. T1 was trained once, with the CNN's recipe: Adam
   1e-3 at a constant rate, no warm-up, no schedule, no weight decay, batch 64. No
   hyperparameter search was run for either family. Whether T1 is limited by capacity, recipe or
   inductive bias is not yet known.
3. **The checkpoint was selected on the same set that is reported** (best validation macro-F1).
   This *flatters* T1 more than the CNN: mean optimism +1.37 pp macro-F1 for T1, +0.07 pp for
   the CNN. It does not explain the CNN's lead. The classical models had no selection at all.
4. **Validation has only 5 Normal recordings** (1,220 windows), so Normal recall and the false
   alarm rate are estimated from 5 recordings. T1's Normal deficit sits mostly in one of them,
   `normal/14.336.csv` at 83.6%.
5. **The "unseen highest severity" split is confounded.** It is the only split that separates
   the models. In MAFAULDA the bearing "severity" folders (0 / 6 / 20 / 35 g) are **added
   imbalance masses**, not defect sizes. The failing held-out recordings of both the CNN and T1
   are bearing faults at 35 g, predicted as **imbalance**. This split therefore partly tests a
   label ambiguity (bearing fault plus heavy imbalance), not only extrapolation in severity.
6. **The N2 "MLP" is not a meaningful MLP baseline.** It has 5 hidden units on 2,048 flattened
   inputs, and its training accuracy is 65%.

The questions in the brief (§12) cannot be answered yet beyond Q1–Q2. §4 lists what is
established so far.

---

## 1. Phase A1: dataset integrity and leakage <a name="a1"></a>

**Split.** I re-derived it from the raw-file listing with the project's own
`split_file_index` (sklearn `train_test_split`, seed 42, stratified by the 4-class label only):

| | Recordings | Normal | Imbalance | Misalignment | Bearing | Setups present |
|---|---|---|---|---|---|---|
| train | 1,365 | 34 | 233 | 349 | 749 | 42 / 42 |
| validation | 195 | 5 | 33 | 50 | 107 | 41 / 42 |
| test (listed, not read) | 391 | 10 | 67 | 99 | 215 | 42 / 42 |

Each item below shows what was checked, how, and the result
(`audit/split_audit.json`, `manifests/`).

- **Recordings are disjoint across the three splits.** Checked by set intersection of relative
  paths. **Pass.**
- **The SP03 caches used exactly this split.** Every `cache_meta.json` (7 kernels) was compared
  with the re-derived split. **Pass:** same train/validation sets, same labels, no test file,
  244 windows per file.
- **Labels are correct.** The index labels were compared with an independent folder → class
  map. **Pass.**
- **No duplicate recordings exist.** SHA-256 over all 1,951 raw CSVs, test included (bytes only;
  the signal was not parsed). **Pass:** 1,951 unique digests.
- **No near-duplicate windows exist across splits.** **Pending (A1e).** Windows inside one
  recording do not overlap (stride = window = 1,024). A cross-split nearest-neighbour search
  needs the full training set, so it goes to Kaggle.
- **Normalization uses no validation or test statistics.** By code reading: the z-score is per
  window and per channel (no dataset statistics), and the amplitude standardizer is fitted on
  training rows (`amp_stats(fam, logsig_host[rtr])`). **Pass.**
- **Augmentation touches training only.** By code reading: noise and gain augmentation run
  only inside the training loop, and the validation noise copies are fixed evaluation
  scenarios. **Pass.**
- **The models see no metadata.** By code reading: the forward pass receives tokens, plus 8 ln σ
  values for the amplitude family. File id, speed, severity and order are used only for
  bookkeeping and metrics. **Pass.**
- **Labels follow their inputs.** In every predictions file the window labels are constant
  within a recording and equal that recording's label in the cache meta. **Pass.**
- **No validation data reaches training batches.** By code reading: the training rows are
  `rows_of_files(train_fids)`, and the pool layout is asserted contiguous. **Pass.**
- **Evaluation does not use labels to predict.** By code reading: `_logits` takes no labels,
  runs in `model.eval()` under `torch.no_grad()`, and labels enter only `cm_of`. **Pass.**

**Fault-setup overlap (the main protocol finding).** 195/195 validation recordings have training
recordings of the same setup. The nearest training speed of the same setup is a median 1.02 Hz
away (p90 1.64 Hz, max 2.66 Hz). This is not leakage under the project's definition
(recording-level separation holds, as CLAUDE.md requires). But it means the random split cannot
measure generalization to a new fault instance or a new operating point. The SP03 E4 hold-outs
(unseen severity / speed band) are the right instrument; they are single-seed so far.

## 2. Phase A2: evaluation correctness

**Recomputation.** All 150 job/part metrics were recomputed from `preds.npz`: window accuracy,
balanced accuracy, macro-F1, per-class precision and recall, false-alarm rate, fault recall,
per-recording accuracy and the per-recording majority vote. **No mismatch with
`result.json`** (`audit/metrics_audit.json`). Denominators are correct: the false-alarm rate is
over Normal windows, and fault recall and the missed-fault rate are over fault windows.

**Independent re-evaluation** (`sp03f_reeval.py`, `audit/reeval_negative_controls.json`). I
rebuilt validation tokens from the 195 raw validation CSVs with
`src.data.make_dataloaders.build_X_y_from_file_index(aggregation_factor=4)`, not the SP03 cache
code (47,580 × 256 × 8, SHA-256 `189b0a30…`). Then I evaluated the saved checkpoints on CPU:

| Checkpoint | Prediction agreement with SP03 | Max \|Δ logit\| | Balanced accuracy |
|---|---|---|---|
| T1 seed 42 | 100.000% | 2.0e-5 | 0.9800 |
| T1 seed 1 | 100.000% | 1.9e-5 | 0.9860 |
| N1 (CNN) seed 42 | 100.000% | 2.3e-5 | 0.9998 |
| N1 (CNN) seed 1 | 100.000% | 3.1e-5 | 0.9999 |
| T2 (amplitude) seed 42 | 100.000% | 6.1e-5 | 0.9986 |

**Window level vs recording level** (`audit/recomputed_metrics.csv`), random split:

| Model | Window balanced accuracy | Worst recording | Recordings < 90% | Majority-vote errors |
|---|---|---|---|---|
| CNN N1 (3 seeds) | 0.9998–1.0000 | 98.8–99.6% | 0 | 0 / 195 |
| T1 (3 seeds) | 0.9786–0.9860 | 58.6–70.9% | 4–12 | **0 / 195** |
| T2 (3 seeds) | 0.9968–0.9986 | 85.7–91.8% | 0–1 | 0 / 195 |
| GBDT-spec (3 seeds) | 0.9997 | 96.7–97.5% | 0 | 0 / 195 |

On the only discriminating hold-out, unseen highest severity (seed 42):

| Model | Window balanced accuracy | Recordings < 90% | Vote errors |
|---|---|---|---|
| T1 | 0.777 | 124 / 290 | 57 |
| CNN N1 | 0.911 | 90 / 290 | 37 |
| T2 | 0.925 | 41 / 290 | 13 |
| T3b | 0.926 | 38 / 290 | **7** |
| GBDT-spec | 0.916 | 45 / 290 | 19 |
| LR-spec_amp | 0.915 | 96 / 290 | 32 |

Here the CNN's worst recordings are `underhang/cage_fault/35g/*` (0–0.4% correct), and T1's are
`overhang/cage_fault/35g/*` and `underhang/outer_race/35g/*`. All are voted **imbalance** (see
§0, point 5).

**Checkpoint selection and learning curves** (`audit/learning_curves*.{csv,json}`, random split,
full data):

| Family | Train acc. at stop | Best epochs | Stop | Selection optimism (macro-F1) |
|---|---|---|---|---|
| T1 | **0.984** | 38, 29, 36 | patience | +0.0137 |
| T1 + noise | 0.975 | 17 | patience | +0.0196 |
| T2 (amplitude) | 0.996 | 57, 22, 15 | budget, patience, patience | +0.0021 |
| T3b | 0.989 | 20, 48, 33 | patience / budget | +0.0118 |
| CNN N1 | 0.999 | — | patience | +0.0007 |
| N2 MLP | 0.647 | 18, 3, 4 | patience | +0.0135 |

Optimism is the best-epoch validation macro-F1 minus the mean of the last 5 epochs. It is a
crude upper bound on what selection on the reported set adds. T1's validation macro-F1 moves by
1–3 points between epochs (sd 0.9–1.7 pp over the last 10 epochs; the CNN's sd is 0.01–0.08 pp), so
picking the maximum on the reported set inflates its score.
The correction (a selection set carved from training recordings, §5) would move T1 **down**, not
up.

## 3. Phase A3: negative controls and cheap perturbations

**Inference-only controls** (11,895 validation windows, every 4th; expected balanced accuracy 0.25):

| Probe | T1 s42 / s1 | CNN s42 / s1 | T2 (amplitude) |
|---|---|---|---|
| zero input | 0.250 / 0.250 | 0.250 / 0.250 | 0.362 |
| constant 1 | 0.250 / 0.250 | 0.250 / 0.250 | 0.508 |
| Gaussian noise | 0.248 / 0.251 | 0.250 / 0.249 | 0.611 |
| untrained, 3 inits | 0.246–0.250 | 0.250 | — |
| stored CNN predictions vs shuffled labels | — | 0.249 | — |

Each degenerate input collapses T1 and the CNN to a single class. The T2 values above chance are
expected, not a leak: its 8 ln σ side inputs still carry each window's real amplitude, and
amplitude alone separates the classes well (SP03: GBDT-amp 96.6%). The controls that need
training (random-label training, A3b) are on the Kaggle list.

**Perturbations** (same windows; out of distribution, so they show sensitivity, not which
feature is used):

| Perturbation | T1 | CNN | T2 (amplitude) |
|---|---|---|---|
| clean | 0.982 | 1.000 | 0.998 |
| circular shift by half a window | 0.951 | **0.997** | 0.993 |
| time reversal | 0.943 | 0.944 | 0.994 |
| block shuffle, 8 blocks (2.56 ms each) | 0.873 | **0.986** | 0.991 |
| block shuffle, 32 blocks (0.64 ms each) | 0.840 | 0.582 | 0.937 |
| channel permutation | 0.310 | 0.260 | 0.459 |
| mask one channel (worst / best) | 0.729 (tan_b1) / 0.980 (tach) | 0.899 (rad_b2) / 1.000 (tach) | 0.790 / 0.998 |

What these numbers suggest (each is a hypothesis for Phase C/D, not yet a conclusion):

- **The CNN appears to rely mostly on local structure under about 2.5 ms.** Shuffling 2.56 ms
  blocks barely affects it (0.986), while 0.64 ms blocks break it (0.582).
- **T1 is sensitive to a circular shift (−3.1 pp) and to coarse block order (−10.9 pp).** A
  stationary vibration window has an arbitrary start phase, so this points to dependence on
  absolute position through the sinusoidal positional encoding. The no-positional-encoding and
  convolutional-embedding ablations (§5, C) test this directly.
- **Neither model uses the tachometer channel.** Masking it costs nothing.

## 4. What is established so far (by evidence level)

| Statement | Level |
|---|---|
| The CNN's 99.99% (window) on the random split is computed correctly and reproduces from the checkpoint. | **Experimentally verified** |
| No recording-level leakage and no duplicate files; labels and metric code are correct. | **Experimentally verified** (near-duplicate window search pending) |
| The random split is setup-interpolative: 195/195 validation recordings have a same-setup training sibling about 1 Hz away. | **Experimentally verified** |
| At recording level (majority vote) the random split does not separate T1 from the CNN (both 100%). | **Experimentally verified** |
| T1 underfits its training data under the SP03 recipe. | **Experimentally verified** (that this is caused by the recipe or by capacity is a **hypothesis**) |
| Selection on the reported set inflates T1 more than the CNN. | **Supported** (crude bound) |
| The CNN relies on local (< 2.5 ms) structure, and T1 on absolute position. | **Hypothesis** (perturbation evidence only) |
| Self-attention is unnecessary on this dataset. | **Unknown.** Needs the trained ablations (C). |
| The ranking changes with longer windows. | **Unknown.** Needs D1. |

## 5. Prioritized plan, cost and approvals

### 5.1 Issues the plan must control

| # | Issue | Type | Correction |
|---|---|---|---|
| P1 | The random split interpolates between setups | protocol | The **primary** comparison protocol becomes the grouped hold-outs (unseen middle severity, unseen highest severity, unseen 37–47 Hz), run with 3 seeds. The random split is kept as a secondary, saturated check. The bearing confound is reported, with a variant that holds out bearing 35 g while keeping imbalance 35 g in training (and the reverse). |
| P2 | Selection on the reported set | evaluation | Select the checkpoint on a **selection set carved from training recordings** (15%, stratified by class and setup, fixed seed), and report validation only. Grouped splits keep their separate selection level. |
| P3 | 5 Normal validation recordings | statistics | Report Normal results per recording. Use paired, recording-level stratified bootstrap CIs across seeds. Pool Normal across the grouped splits. |
| P4 | T1 trained with an untuned shared recipe | training fairness | Recipe R1 (AdamW, warm-up and cosine decay, weight decay, gradient clipping), plus an **equal-budget** search (same number of configurations) per family. |
| P5 | Pointwise token embedding | architecture | Convolutional embedding and CNN stem (H1) variants. |
| P6 | Weak N2 "MLP" | baseline | Replace with M1, a token-wise MLP with mean pooling (no time mixing), which is also the attention-free floor. |

### 5.2 Staged campaign (Kaggle, 2 × T4 sessions)

Costs use SP03 timings: T1 at about 94 s per full-data epoch, about 50 epochs, about 80 min
per job on a shared T4. The CNN takes 10–20 min. The new harness will use mixed precision, a
larger batch inside the R1 search, and a per-epoch window subsample, which should cut these by
roughly 2–3×. S1 measures that before anything larger is launched.

| Stage | Content | Jobs | Estimated GPU session-hours | Approval |
|---|---|---|---|---|
| **S1** | A4 exact reproduction of T1 and CNN seed 42 (original code); A3b random-label training (recording-level and window-level permutation, short budget); B0 T1 and CNN re-run under the corrected selection protocol P2; A1e near-duplicate window search (CPU); timing calibration of the new harness | ~8 | **~2** (+0.5 CPU) | low cost: proceeding unless you object |
| S2 | B screening, 1 seed, protocols random-P2 + unseen highest severity: T1, T2 (2-layer), T3 (d=64), T4 (4-layer), H1 (stem + Transformer), conv-embedding T1, C1 (N1), C2 (wider CNN), C3 (dilated CNN), H2 (CNN + attention), M1; recipe R1 (R0 results are reused from SP03) | ~22 | ~6–9 | **needed** |
| S3 | B3 equal-budget search (lr × weight decay × dropout, 6 configurations) for the best Transformer and the best CNN | ~12 | ~3–4 | **needed** |
| S4 | C trained ablations: no attention, token-MLP mixer (parameter-matched), local attention (±8 tokens), no positional encoding, learned positional encoding, conv embedding, CNN with and without attention; 2 protocols | ~16 | ~3–4 | **needed** |
| S5 | D1/D2: raw-signal cache (CPU ~1 h); windows 256–8,192; aggregation 1/2/4/8 and convolutional tokenization; for the best Transformer (with a stem, so that L stays ≤ 512), the best CNN and H1 | ~30 | ~6–8 | **needed** |
| S6 | E1/E2: evaluation only (white, coloured and impulsive noise; gain, offset, clipping, channel dropout) on finalists, plus matched noise-augmented training of 3–4 finalists | ~6 | ~3 | **needed** |
| S7 | E3: finalists (≤ 5) × 3 grouped splits (+ the 2 bearing-confound variants) × 3 seeds, reusing seed 42 where valid | ~45 | ~7–8 | **needed** |
| S8 | E4: data efficiency 5/10/25/50% × finalists × 3 subset seeds | ~30 | ~3 | **needed** |
| S9 | Multi-seed confirmation on random-P2 + INT8/INT10 software quantization of the finalist CNN and hybrid (CPU) | ~10 | ~2 (+1 CPU) | **needed** |
| | **Total** | ~180 | **~35–45 GPU session-hours + ~3 CPU-hours** | |

That total is about 1.5 weeks of a 30 h/week Kaggle GPU quota. Later stages are cut on
evidence: a family that loses clearly in S2/S3 does not enter S5–S8.

**Not proposed (each needs a separate approval):** HLS, Vivado or board work on any new model;
the final held-out test evaluation (a locked-protocol draft will be prepared after S9).

### 5.3 Phase F and G work without GPU

- **F (literature):** a targeted review is the next local work item. It uses no compute and
  will be written to the final report with verified DOIs only.
- **G (hardware, analytic):** `hardware/analytic_costs.csv` already counts params, MACs, the
  attention matrix and nonlinear operations for every zoo model at L = 64–2,048. At L = 256:

| Model | Params | MAC / window | Attention-matrix elements | Notes |
|---|---|---|---|---|
| T1 (deployed, measured 14.95 ms on board) | 9,492 | 6.36 M (4.19 M attention) | 262,144 | |
| T1, no attention | 5,268 | 1.11 M | 0 | |
| T1, local ±8 attention | 9,492 | 2.44 M | 17,408 | if implemented banded |
| H1 stem + Transformer | 16,244 | 1.34 M | 16,384 | 64 tokens |
| CNN N1 | 8,948 | 0.88 M | 0 | |
| CNN + 1-head attention (H2) | 13,236 | 1.41 M | 4,096 | |

  With an 8,192-sample window (L = 2,048), T1 would need **286 M MAC and 16.8 M attention
  elements** per window: about 45× today's cost, which cannot run in real time on the Z-7020
  core. A stem (25 M) or local attention (19.5 M) is required there, while the CNN needs 7.1 M.
  All CNN and hybrid figures are **analytic estimates, not FPGA measurements.**

## 6. Reproduction

```bash
git checkout research/sp03-followup-attention-audit
python -m pytest -q tests/test_sp03f_models.py
python -m tools.research.sp03f_audit all            # split, metrics, curves (seconds)
python -m tools.research.sp03f_audit hashes          # SHA-256 of raw CSVs (~3 min, I/O)
python -m tools.research.sp03f_reeval                # needs data/raw/mafaulda; ~12 min CPU
```

`artifacts/research/SP03_FOLLOWUP/local_cache/` (rebuilt validation tokens, 390 MB) is not
versioned.

## 7. Deliverables status

| Deliverable | Status |
|---|---|
| This report (interim) | Phase A complete; B–G planned |
| `docs/reports/sp03_followup_attention_audit_summary.md` | interim summary written |
| `docs/reports/sp03_followup_attention_audit_fa.md` | to be written once B–E results exist, so the Persian text explains measured results rather than a plan |
| Experiment ledger | `artifacts/research/SP03_FOLLOWUP/experiment_ledger.json` |
| Locked final-test protocol draft | after S9 |
