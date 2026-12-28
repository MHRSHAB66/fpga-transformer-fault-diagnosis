# Evidence Traceability — Final Presentation Draft

Maps every quantitative claim of `FPGA_Transformer_Final_Presentation_Draft.pptx` to its source.
Paths are relative to the repository root. "Branch" means the file lives on that git branch, not on
`main`. **Kind:** SW = measured in software (Python / g++ C-model) · HLS = Vitis HLS C-synthesis
estimate · ROUTE = Vivado post-route report · BOARD = measured on the physical MYIR Z-Turn XC7Z020 ·
AN = analytical · DER = derived for this presentation from recorded board outputs.

Common definitions: test split = 391 MAFAULDA files → 95,404 windows (1024 × 8, stride 1024);
class map 0 normal · 1 imbalance · 2 misalignment · 3 bearing_fault.

## Model and numerics

| Claim (slide) | Value | Model / protocol | Kind | Source |
|---|---|---|---|---|
| 2-layer baseline (2, 7, B10) | 98.22% test; 18,036 params; fault recall 99.75%, false alarm 2.34% | 2-layer FP32, SEQ 1024, 95,404 | SW | `artifacts/runs/2layer_baseline/results/metrics.json`; Progress-2 slides 11–12 |
| 1-layer candidate (2, 7) | 9,492 params; val 98.28% (tuning) | F_1layer | SW | Progress-2 slide 9; `docs/architecture_search.md` |
| 1-layer FP32 test (7, B10) | 97.55% | F_1layer, SEQ 1024 | SW | `docs/DECISION_LOG.md` D018; `experiment_design.md` reference metrics |
| MACs per window (7, 17) | 151.26 M / 75.76 M / 6.36 M | 2-layer 1024 / 1-layer 1024 / 1-layer 256 | AN | count of the model graph (see notes of slide 7); 75,760,192 matches `artifacts/results/hls_z7020_current_summary.json` |
| Attention share 89% (7) | 67,108,864 / 75,760,192 | 1-layer, SEQ 1024 | AN | `docs/reports/hls_attention_bottleneck_analysis.md` |
| First integer check (8) | 98.29 → 98.19%; max Δlogit 3.2e-6 | 2-layer, INT16 full-integer, 2,928 test windows | SW | `artifacts/quantized/integer_accuracy.json` |
| Bit-width sweep (9) | acc 96.23/96.18/96.15/96.38/88.68%; imbalance 95.11/94.78/94.78/96.44/65.78%; float 96.40% | F_1layer SEQ 1024, 4,000-window test subset | SW | `kaggle/sweep_multibit/_out/integer_multibit_sweep_F.json` |
| INT10 full test SEQ 1024 (9, B10) | 97.11% (92,650) | F_1layer INT10, 4 shards | SW | `kaggle/int10_shard/int10_fulltest_combined.json` |
| Hybrid INT8 drop (9) | ≤ 0.05 pp | 2-layer hybrid | SW | Progress-2 slide 13 |
| INT8 mechanism (9) | probability-mass truncation | validation, 47,580 windows | SW | `docs/research/experiment_ledger.json` entry A02 |
| Calibration (10) | 20 train files, 4,880 windows; max-abs | deployed scales | SW | `artifacts/quantized/f_seq256_int10/integer_config.json`; `src/quantize/integer_model.py` (`CalibStats.update`) |
| Score worked example (10) | Mq = 1,581,020,825; 12,345 → 17.75 → 18; s_scores 0.2286 | deployed constants | AN | `hls/f1_int10_seq256/vitis/weights_int10.h` (`M_l0_scores_q40`); integer_config.json |
| Residual ratios (10) | 0.1276 / 0.9945; 140,258,591,959 / 1,093,452,731,930 | deployed constants | AN | weights_int10.h (`add_l0_res1_q40`) |
| exp LUT 134 entries, Q15; rsqrt 256; GELU 1,023 (11) | | deployed core | — | weights_int10.h (`exp_clamp_l0 = 133`); deployed HLS top; `src/quantize/integer_ops.py` |
| Numeric-contract tests (11, 27, B2) | 32 tests, 0 mismatches; LUT ≤ 0.5 code; softmax ≤ 2/511 | deployed INT10 core | SW | `docs/reports/day2_quantization_validation_20261120.md` §1 |

## HLS and implementation

| Claim (slide) | Value | Kind | Source |
|---|---|---|---|
| First core 742 ms (12, 14, B3) | 74,246,781 cycles @ 10 ns, XC7Z020 | HLS | `hls_attention_bottleneck_analysis.md`; `artifacts/results/hls_z7020_q40_bounded_snapshot/` |
| Cycle split (12) | context 45.2%, scores/max/exp/div 5.6% each, overhead 31.3% | AN normalized to HLS total | `hls_attention_bottleneck_analysis.md` |
| No report / SEQ=64 probe (12) | full syntheses stopped after 20 min; SEQ=64 completed | HLS | `docs/reports/hls_experiment_log_2026-09-19.md` |
| 139% LUT on XC7Z010 (12) | 24,518 / 17,600 | HLS | same; `artifacts/results/hls_z7010_seq1024_finish_token_csynth.rpt` |
| T1 K-banking (13, 14, B3) | score II 4 → 1; 44.93 M → 32.84 M | HLS | `docs/reports/hls_throughput_study.md` |
| Campaign variants (14, B3) | 742.5 / 369.9 / 449.3 / 328.4 / 257.6 / 98.4 / 72.1 / 62.3 ms | HLS | `weekly_11_engineering_log.md`; `hls_throughput_study.md`; `hls_realtime_continuation.md` |
| Failures (15) | BRAM 382/280; hang; −2,048 cycles/+4,414 LUT; fill 14→23; BRAM 296/280; vote +7.3 k LUT / 51 k-LUT IP / +241 LUT | HLS / ROUTE | `weekly_11_engineering_log.md`; `hls_realtime_continuation.md`; `paper_readiness_review_20261110.md` §6 |
| Attention wall (16) | 6,229,677 = 1,328,374 + 4,893,100; 2.39×; df_attn 4,773, finish 4,452; ≈ 5.9 M floor | HLS (+AN floor) | `hls_realtime_continuation.md` |
| SEQ=256 prediction (17) | ≈ 1.47 M cycles | AN | `hls_realtime_continuation.md` Phase 3 |
| SEQ=256 interval (17, 19, B5) | 1,490,527 cycles = 14.905 ms | HLS | `artifacts/results/seq256_dma_system_dsp_margin_dma16_z7020_20261008/hls_reports/transformer_top_csynth.rpt` |
| SEQ=256 float test (17, B10, B11) | 97.65% (93,161); macro-F1 95.46%; normal recall 87.30% | SW | `artifacts/experiments/transformer_f1_seq256_pool4/kaggle_v3/seq256_pool4/summary.json` |
| SEQ=1024 float normal recall (17, B11) | 98.98% | SW | `experiment_design.md` reference metrics |
| Acceptance criteria (B11) | ≥96% / ≥95% / no class drop > 3 pp / INT10 ≤1 pp | — | `experiment_design.md` |
| Per-query interval V3 (19) | 4,464 = finish_token 4,452; df_attn 2,853; head 718 | HLS | branch `research/sp04-dsp-resource-optimization`: `artifacts/research/SP04_DSP_Optimization/README.md` §2 |
| V2 interval (19, B5) | 1,502,098 cycles = 15.02 ms | HLS | `onchip_preprocessing_20261109.md` |
| Post-route per build (20, 23, B5) | LUT/FF/BRAM/DSP/WNS as in B5 | ROUTE | `artifacts/results/seq256_dma_{system_dsp_margin_dma16_z7020_20261008,argmax_z7020_20261022,raw_argmax_z7020_20261109,vote_z7020_20261110,vote_noiseaug_z7020_20261111}/vivado_reports/post_route_{utilization,timing_summary}.rpt` |
| HLS vs routed (20) | LUT 52,864 → 31,734; DSP 156 → 210 | HLS / ROUTE | dma16 `transformer_top_csynth.rpt` vs `post_route_utilization.rpt` |
| MAX_DSP margin cost (20, notes) | +795 LUT, +286 FF, WNS 0.280 → 0.036 ns | ROUTE | `docs/reports/hls_seq256_int10_results.md` §5 |
| XC7Z010 capacity / campaign (20, B4) | 17,600 LUT, 80 DSP, 60 tiles; variants v3–E | HLS | `docs/reports/hls_z7010_fitting_campaign.md`; SP04 README §3 (H) |

## System and board

| Claim (slide) | Value | Kind | Source |
|---|---|---|---|
| Board / PS / PL (21, 22) | MYIR Z-Turn XC7Z020-1CLG400C, PYNQ 2.4, Python 3.6, 100 MHz | — | dma16 build README; `docs/project_status.md` |
| DMA length fix (22) | 14-bit (16 KB) → 16-bit (64 KB); single 32,768-B frame, TLAST word 8191 | ROUTE / BOARD | dma16 build README; `consolidated_results_20261022.md` §6 note; `artifacts/deploy/seq256_z7020_pynq_dma16_py36_20261008/config/hwh_contract.json` |
| Golden 16/16 on board, full test same day (22) | 97.7684% | BOARD | `artifacts/results/fpga_fulltest_20261008_141335/fpga_fulltest_metrics.json` |
| UART (4, 22) | 10,000/10,000 byte-identical; 48.80 frames/s; 52 B/frame ≈ 23% of 115,200 baud | BOARD | `docs/reports/uart_result_path_20261109.md` |
| Input data rate (22) | 32,768 B × 48.83/s ≈ 1.6 MB/s vs ≈ 11.5 KB/s | AN | arithmetic |
| GUI screenshot (22) | real, rehearsal 2026-10-23 | BOARD | `artifacts/results/demo_rehearsal_20261023/screenshots/D3_mid_run.png` |
| V1 accuracy (23, 28, B10) | 97.7684% (93,275); macro-F1 95.6539% | BOARD | `fpga_fulltest_20261008_141335/fpga_fulltest_metrics.json` |
| V2/V3 per-window (23, 24, B10) | 97.7705% (93,277) | BOARD | `onchip_preprocessing_20261109.md`; `raw_core_board_fulltest_20261111_130927/fulltest_check.json` |
| V2 algorithm and overhead (24) | +4,904 LUT, +5,211 FF, +6 BRAM, +0 DSP; +0.13 ms; p50 16.03 vs 15.95 ms; 41/41; 46 windows change | ROUTE / HLS / BOARD | `onchip_preprocessing_20261109.md` §3–4 |
| V3 vote (23, 25) | 99.084%; median 2 / max 4 windows; 232 transitions; +241 LUT, +186 FF; votes = Python | BOARD / ROUTE | `raw_core_board_fulltest_20261111_130927/{fulltest_check,vote_transition_recheck}.json`; `paper_readiness_review_20261110.md` §6 |
| V3 recall / false-alarm before–after vote (25) | normal 87.2 → 95.3%; FAR 12.79 → 4.71% | DER | `docs/presentation_final_v2/derived/vote_per_class_metrics.json` (script `build/derive_vote_metrics.py`) |
| Per-recording vote 99.56% (25, notes) | excludes first k−1 windows | SW on board predictions | `paper_readiness_review_20261110.md` §3 |
| V4 sweep (23, 26) | acc 97.77/97.73/96.77/93.16/82.78 vs 97.40/97.40/97.19/96.19/90.13; normal 87.2/85.9/69.2/25.7/0.25 vs 96.6/96.5/95.7/93.8/88.8 | SW (C-model = board) | `paper_readiness_review_20261110.md` §5 |
| V4 on board (23, 26, B10) | clean 97.4016% / vote 98.767%; 0 dB 90.1304% / 93.835%; deployed 0 dB 82.7827% / 83.941% | BOARD | `raw_core_board_fulltest_20261111_{155757,163200,170226}/` |
| V4 false alarms (26) | 3.44 → 1.31% | DER | `derived/vote_per_class_metrics.json` |
| V4 LUT / WNS (23, B5) | 36,788; +0.035 ns | ROUTE | vote_noiseaug build reports |
| Bit-exactness (23, 27) | 95,404/95,404 logits per version | BOARD + SW | `consolidated_results_20261022.md` §2.2; `onchip_preprocessing_20261109.md`; paper review §5–6 |
| Goldens (27) | 16 / 40 (16 ties) / 41 (8 ties, 4 edge) | SIM / BOARD | consolidated §4; onchip report §4 |
| Calibration discrepancy (27, B7) | 225 / 124 / 93 / 8 / 31 | SW | `consolidated_results_20261022.md` §2.3 |
| Ties (B7) | 98 windows; 29 vs 67 right | SW | same §2.4 |
| Confusion matrix and per-class (28) | as on slide | BOARD | `artifacts/results/final_figures_20261109/figure_data.json` (`confusion_matrix`, from `fpga_fulltest_20261008_141335/fpga_pred.txt`) |
| AUC (28) | macro 0.9991 | SW on board logits | `consolidated_results_20261022.md` §8 |
| Bootstrap CI (28) | 97.29–98.26%; normal recall 79.9–93.6% | SW | `paper_readiness_review_20261110.md` §2 (`artifacts/results/paper_analysis_20261110/bootstrap_ci.json`) |
| Unseen highest severity (28, 32, B8) | 74.26 / 74.09% | SW (float retrain) | `paper_readiness_review_20261110.md` §4 |

## Real time

| Claim (slide) | Value | Boundary | Kind | Source |
|---|---|---|---|---|
| Requirement (6) | 50 kHz / 1024 = 48.83/s; 20.48 ms | — | AN | `src/config.py`; consolidated §3.1 |
| R0 default scheduling (29, B6) | 73 misses / 30,000; max 43.86 ms | RAM → class | BOARD | `docs/reports/hard_rt_calibration_power_20261024.md`; audit §2 |
| R1/R2/L1/K1–K3 (29, B6) | 0 misses; max 16.55 / 16.51 / 16.56 / 16.45–16.47 ms | RAM → class, SCHED_FIFO 50, CPU 1 | BOARD | `hard_rt_*_20261024.md`; branch `research/end-to-end-real-time`: `docs/reports/end_to_end_real_time_audit.md` §2 |
| V2 RT (23, 29) | 0 / 30,000; max 16.64 ms | same | BOARD | `onchip_preprocessing_20261109.md` |
| V3 30 k, endurance (29, B6) | 0 / 30,000 (16.66); 0 / 300,000 (17.58); 0 / 1,400,000 (19.25); identity asserted | same | BOARD | `paper_readiness_review_20261110.md` §6–7; audit §2 |
| V3 100 k identity-verified, V4 30 k (23, 29, 31, B6) | 0 / 100,000 max 16.94 ms; 0 / 30,000 max 16.76 ms | same | BOARD | audit §8 (branch) |
| Max grows with length (29) | 16.6 → 17.6 → 19.3 ms | | BOARD | audit executive summary (branch) |
| 95% bound (B6) | ≈ 1.4·10⁻⁵ | | AN | audit executive summary (branch) |
| SD-loop throughput (29) | 60.94 inf/s; 723 iterations > 20.48 ms | SD/gzip input loop | BOARD | consolidated §3.2–3.4 |
| FPGA core bound (29, 30, 31) | 15.0 ms (V3 15.02–15.04 ms) | core only | HLS | audit executive summary; SP04 README §1 |
| ARM baseline (29, 31) | 216.5–218.6 ms p50; ≈ 14× | inference call only | BOARD | `docs/reports/cpu_baseline_20261109.md` |
| E2E steps (30, B9) | 29,866/30,000; ≥ 4,533; 189/3,000; 11/3,000; 47/100,000; 42/100,000 | window ready → result at PC | BOARD | branches `research/end-to-end-rt-optimization`: `docs/reports/end_to_end_rt_optimization_summary.md`; `research/end-to-end-rt-tail-latency`: `docs/reports/end_to_end_rt_tail_latency_summary.md` |
| E2E best (30) | 99.958%; median 15.52, p99 16.06, max 49.11 ms | same | BOARD | tail-latency summary (branch) |
| Native board loop (notes 30) | median 15.05, max 15.15 ms / 250,000 | DMA start → result sent | BOARD | tail-latency summary (branch) |

## Future work numbers

| Claim (slide) | Value | Kind | Source |
|---|---|---|---|
| SP01 (18) | 22,021 Hz line in all 7 sensor channels; AUC 0.50 / 0.42; 3% energy kept, folds to 2.98 kHz; probe 99.7 vs 99.9% | SW (train/val) + AN | `docs/reports/aggregation_spectral_analysis_20261218.md` §0 (on the current branch; research) |
| 4-tap mean response (18) | |H(f)| = |sin(4πf/fs)/(4 sin(πf/fs))|, −3.7 dB at 6.25 kHz | AN | same §0 point 1; computed in `build_deck.py` |
| SP02 (32) | normal recall 95.98 → 98.69% (val, 1 seed); gain-sensitive | SW | `docs/reports/amplitude_aware_transformer_20261218.md`; ledger SP02 |
| SP04 (32) | 210 → 150 DSP, 27,765 LUT, WNS +0.297 ns, bitstream a868b3e8; not on board | ROUTE | branch `research/sp04-dsp-resource-optimization` commit `28ff5af`: `artifacts/research/SP04_DSP_Optimization/builds/C3_k1_impl_maxdsp210/` |
| Power estimate (32) | 2.35 W on chip (V2), IP 0.63 W — estimate | Vivado vectorless | `paper_readiness_review_20261110.md` §3 |

## Visual assets

| Asset | Status |
|---|---|
| Template, logos, fonts | from `assets/template_FPGA_Fault_Diagnosis_Progress-2.pptx` (byte copy of `C:\Users\mine_pc\Downloads\FPGA_Fault_Diagnosis_Progress-2.pptx`, sha256 `1198f37f…3a34`) |
| GUI screenshot (slide 22) | real: `artifacts/results/demo_rehearsal_20261023/screenshots/D3_mid_run.png` |
| Board photograph (slide 22) | **missing** — red placeholder |
| All charts | native, editable PowerPoint charts built from the numbers above |
| All diagrams | editable shapes |
