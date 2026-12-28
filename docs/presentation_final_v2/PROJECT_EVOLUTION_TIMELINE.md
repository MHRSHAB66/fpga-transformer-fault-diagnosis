# Project Evolution Timeline (from the progress presentation to the final system)

Reconstructed from repository evidence on 2026-12-25 for the final presentation. Every row names its
source. **Certainty:** *documented* = a dated report/commit says so; *inferred* = derived from
indirect evidence (flagged); *unknown* = not recorded.

Note on dating: the September HLS work was committed to `main` in delivery merges on 2026-10-08
(`c5ab90f`, `b8feb2f`, `9f3f1d8`, `fa79df3`), so commit dates for that month are not the work dates.
September dates below come from the reports' own dates.

## 0. Starting point (state shown in the progress presentation, `FPGA_Fault_Diagnosis_Progress-2.pptx`)

| Item | State at that time | Source |
|---|---|---|
| Software baseline | 2-layer FP32 Transformer, d=32, 4 heads, FFN 64, 18,036 params, SEQ=1024, test 98.22% (95,404 windows) | Progress-2 slides 8–11; `artifacts/runs/2layer_baseline/results/metrics.json` |
| FPGA candidate | F_1layer, 9,492 params, val. 98.28% (tuning run) | Progress-2 slide 9 |
| Quantization | hybrid INT16 (matmuls only); Softmax/LayerNorm/GELU float | Progress-2 slide 13 |
| Verification | NumPy fixed-point simulator, 16 golden vectors, |Δlogit| < 0.05 | Progress-2 slide 14 |
| Attention memory | analytical: 1024×1024 scores per head, ~2 MiB at INT16 | Progress-2 slide 15 |
| Hardware | no HLS core, no synthesis, no board selected; UART proposed | Progress-2 slides 16–20 |
| Open decisions | depth, normalization, precision, HLS vs RTL | Progress-2 slides 17–18 |

The deck's content matches the mid-August 2026 state. **Uncertainty:** the repository already
contained the full-integer reference (2026-08-11) and the INT10 sweep (2026-08-15) when the
August decisions were logged (D013/D014, 2026-08-16); the deck does not show them. The exact date
the deck was presented is not recorded in the repository.

## 1. Chronology

| Date (2026) | Event | What changed / why | Evidence | Certainty |
|---|---|---|---|---|
| Aug 11 | Full-integer reference (`IntegerTransformer`) and bit-exact portable C++ core | Softmax/LN/GELU made integer (LUTs, integer loops); 2-layer model float 98.29 → integer 98.19% on a 2,928-window test subset | commits `843e027`, `5eb9c27`; `artifacts/quantized/integer_accuracy.json` | documented |
| Aug 15 | Multi-bit integer sweep [16,14,12,10,8] on F_1layer; full-test INT10 by 4 Kaggle CPU shards | INT8 collapses imbalance (65.8%); INT10 ≈ float; full test INT10 97.11% vs float 97.55% | commits `23b5da2`, `cd2a97d`; `kaggle/sweep_multibit/_out/integer_multibit_sweep_F.json`; `kaggle/int10_shard/int10_fulltest_combined.json` | documented |
| Aug 16 | D013 (F_1layer for FPGA), D014 (INT10) | user confirmation | `docs/DECISION_LOG.md` | documented |
| Aug (lab) | Lab board identified as EBAZ4205 (XC7Z010) | small device (17,600 LUT, 80 DSP) | `docs/applications/deai_thesis_summary/review_fa.md` item 10 | documented (date approximate) |
| Aug 19 | D005 corrected (per-window z-score), D016 (normalization on host for prepared windows; on-chip needed for sensors), D017 (keep 50 kHz: "22 kHz bearing feature"), D018 (config = 1 layer) | | `docs/DECISION_LOG.md` | documented |
| Sep 18–19 | First Vitis HLS 2020.2 runs of the SEQ=1024 INT10 core | full-length syntheses gave no report; SEQ=64 probe fine; Q40 finish_token variant: 139% LUT on XC7Z010; `double` constants replaced by Q40 integers | `docs/reports/hls_experiment_log_2026-09-19.md` | documented |
| ≤ Sep 25 | Baseline XC7Z020 estimate: 74,246,781 cycles (742 ms) | analytical attribution: context loop 45% (1 MAC/cycle) | `docs/reports/hls_attention_bottleneck_analysis.md` | documented |
| Sep 25 | v1 context-loop restructure 2.0× faster but BRAM 136%; v2 no-inline hang; v3 `linear_fixed` fits (449 ms) | weight-ROM replication diagnosed | `docs/reports/weekly_11_engineering_log.md` | documented |
| late Sep | XC7Z010 fitting campaign A–E: only fully shared arithmetic (E) fits (86% LUT) at 491 ms | device too small for a fast SEQ=1024 core | `docs/reports/hls_z7010_fitting_campaign.md` | documented (exact day not recorded) |
| late Sep | Throughput campaign T1 → prefix_opt2: 742 → 62.3 ms, LUT 94%; K/V DATAFLOW rejected; softmax-pass gate rejects all variants | "attention wall": query region 4.89 M cycles > 2.048 M budget | `docs/reports/hls_throughput_study.md`, `docs/reports/hls_realtime_continuation.md` | documented (exact days not recorded) |
| late Sep | Phase 3 authorized: 4:1 token aggregation (SEQ=256), retrain F_1layer | only lever that cuts both N² attention and per-token work; analytical ≈1.47 M cycles | `hls_realtime_continuation.md` (Phase 3); `artifacts/experiments/transformer_f1_seq256_pool4/experiment_design.md` | documented; authorization date unknown |
| late Sep | SEQ=256 retrained on Kaggle T4 (scratch beats warm-start on val macro-F1); test 97.65% | normal recall 87.3% (SEQ=1024 float: 99.0%) | `kaggle_v3/seq256_pool4/summary.json` | documented |
| late Sep | **Not recorded:** evaluation of the per-class acceptance criterion; decision-log entry for the switch vs D017 | | SP01 §8; no D019 | gap |
| Sep 30 | SEQ=256 INT10 core: HLS 14.905 ms; DMA-integrated Vivado post-route met (WNS +0.036 ns, 210/220 DSP) on provisional XC7Z020 | | `docs/reports/hls_seq256_int10_results.md`; `seq256_preboard_readiness.md` | documented |
| Oct 8 | First physical board session, MYIR Z-Turn XC7Z020 | DMA built with 14-bit length (16 KB) blocked the 32 KB frame → rebuilt with 16-bit length; golden 16/16; full test 97.7684%; live 120-window run | `artifacts/results/seq256_dma_system_dsp_margin_dma16_z7020_20261008/README.md`; `fpga_fulltest_20261008_141335/`; tag `fpga-demo-validated-20261008` | documented |
| Oct 22 | Board logits = C-model = INT10 reference (export scales) on 95,404/95,404; "+0.03 pp" traced to 12- vs 20-file calibration; overlapped input read 60.94 inf/s | | `docs/reports/consolidated_results_20261022.md` | documented |
| Oct 22–23 | argmax register in PL (V1 + argmax) built, routed, validated (40/40 golden incl. ties) and deployed | class decided in FPGA logic | same, §4; `live_guard_argmax_progress_20261022.md` | documented |
| Oct 24 | Board-side hard-RT acceptance: 0/30,000 ×2 and 0/100,000 (SCHED_FIFO, RAM input), 73 misses with default scheduling; PREEMPT_RT tried (no gain); CONF temperature T=1.4248; end-to-end through PC GUI not hard RT; power blocked | | `docs/reports/hard_rt_*_20261024.md`, `e2e_hard_rt_verdict_20261024.md`, `power_measurement_blocker_20261024.md` | documented |
| Nov 9 | V2: preprocessing in PL (raw 24-bit input), 3 builds to close timing; UART result path 10,000/10,000; ARM CPU baseline 219 ms | | `docs/reports/onchip_preprocessing_20261109.md`, `uart_result_path_20261109.md`, `cpu_baseline_20261109.md` | documented |
| Nov 10 | Paper-readiness review: stricter splits, noise sweep, bootstrap CIs, Vivado power estimate | | `docs/reports/paper_readiness_review_20261110.md` | documented |
| Nov 10–11 | V3: temporal vote in PL (3 builds: 32-bit bloat, early-exit FSM bloat, select chain +241 LUT); board 99.084% | | same §6; commit `cf1aa7f` | documented |
| Nov 11 | V4: noise-augmented weights on the V3 core (separate bitstream); 0 dB 90.13% vs 82.78% | | same §5; commit `8914162` | documented |
| Nov 11–12 | Endurance: 300,000 and 1,400,000 windows, 0 misses (max 19.25 ms) — bitstream identity not recorded | | same §7; commit `cef5ca4`; audit §2 | documented |
| Nov 13–14 | Research program A/B (exact divider A05 board-validated, integrity cores B02–B04, Q01/Q02, Z01 backup) | not in the deployed design | `docs/research/experiment_ledger.json`, `audit_resolution_20261114.md` | documented |
| Nov 20–21 | Day-2 numeric-contract tests (32) and calibration-size sweep; keep 20-file scales | | `docs/reports/day2_quantization_validation_20261120.md` | documented |
| Dec 18 | SP01 spectral analysis (D017 rationale does not hold; normal-recall drop unexplained); SP02 amplitude-aware model (software) | research branches | `docs/reports/aggregation_spectral_analysis_20261218.md`, `amplitude_aware_transformer_20261218.md` | documented |
| Dec 19–25 | SP03 model comparison and follow-up (outside the scope of this presentation) | research branches | `docs/reports/model_comparison_benchmark_20261219.md` | documented |
| Dec 20 | End-to-end real-time audit, optimization, tail latency: board boundary 0/100,000 (V3, hash recorded), PC path soft RT (42/100,000 late) | research branches, not merged | branches `research/end-to-end-real-time` (`0c545cf`), `-rt-optimization` (`0094041`), `-rt-tail-latency` (`4377cbe`) | documented |
| Dec 24–25 | SP04 DSP optimization: C3 one-key-per-cycle heads, post-route 150 DSP / 27,765 LUT / WNS +0.297 ns; not on the board | research branch, ongoing | `research/sp04-dsp-resource-optimization` (`ec5a265`, `28ff5af`) | documented; ongoing |

## 2. Causal chain used in the talk (each link documented)

1. Real-time requirement 20.48 ms per window (config) → model reduced to 1 layer (D013: relative cost).
2. FPGA needs no floating point → full-integer reference with LUT nonlinearities (Aug 11).
3. Bit-width sweep → INT10; hybrid INT8 result did not carry over (A02 later explains the mechanism).
4. First HLS core 742 ms → measured bottleneck → campaign of pragma/structure changes → 62 ms at 94% LUT.
5. Measured floor of the query region (4.89 M cycles) > budget → token count is the only remaining lever → SEQ=256 (Phase 3).
6. SEQ=256 core 14.9 ms → integrated with DMA → first board run exposes the DMA length bug → V1 validated.
7. Bit-exact board-vs-reference → argmax moved into PL → board-side deadline tests.
8. D016 (sensor path needs on-chip normalization) → V2.
9. Weak normal class / false alarms → temporal vote (V3).
10. Normal-class collapse under noise → noise-augmented training (V4).
11. "Is the whole system real time?" → end-to-end study: board yes (empirical), PC path soft RT.

## 3. Uncertainties and gaps

- Date the progress presentation was delivered: not in the repository.
- Why the MYIR Z-Turn was used instead of the lab EBAZ4205: only "the design did not fit the Z-7010" is recorded.
- The SEQ=256 adoption date and authorization: "late September", not exact.
- Per-class acceptance criterion of SEQ=256 not evaluated at adoption (failed for normal); no D019 entry.
- Bitstream identity of the V2/V3 runs before 2026-12-20 is asserted, not recorded.
- The reason Ethernet carried results first (Oct 8) is not documented beyond "the UART carried the boot console".
