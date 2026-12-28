# Evidence traceability — BSc thesis extended technical summary (DEAI)

Document: `Mehrdad_SheikhAbbasi_BSc_Thesis_Summary.pdf` (source `thesis_summary.tex`).
Prepared 2026-12-23 from the local repository `G:/aut/project/fpga_fault_diagnosis`
(checked-out branch `research/end-to-end-rt-tail-latency` @ `4377cbe`, which contains `main` @ `f9720eb`
plus the three end-to-end branches). Research branches read with `git show` without checkout:
`research/sp01-aggregation-spectrum` @ `cc88e35`, `research/sp02-amplitude-aware` @ `ca67eaf`,
`research/sp03-model-comparison` @ `a3b4e76`. All local branch heads equal `origin/*`.

Paths are relative to the repository root. "Script check" means the value is recomputed from raw data by
`docs/applications/deai_thesis_summary/scripts/make_figures.py`, which aborts if it differs from the quoted value
(13 checks, all passing on 2026-12-23).

Evidence levels: SW = software measurement; SIM = C-model / HLS C-simulation; EST = HLS C-synthesis estimate;
PR = Vivado post-route report; HW = physical-board measurement (MYIR Z-Turn, XC7Z020-1CLG400C);
AN = analytic/derived.

## 1. Identity and status

| Claim | Source | Notes |
|---|---|---|
| Official thesis title "Design and Implementation of a Real-Time Machinery Condition Monitoring System Using a Transformer Neural Network on FPGA" | `docs/project_definition/extracted/MehrdadSheikhAbbasi_Proposal_v5_Final_Signed.md` (English Title section) | Signed proposal v5; the summary's display title differs on purpose and the official title is quoted in the Status note. |
| Supervisor: مرتضی صاحب‌الزمانی → "Dr. Morteza Saheb-al-Zamani" | same file, signatures section | Romanisation as requested by the author; the DEAI cover letter uses "Saheb-Zamani" (see `review_fa.md`). |
| Thesis not yet written up or defended; graduation expected February 2027 | Author's statement; proposal deadline note (30 Bahman) | No thesis source exists in the repository (`docs/reports/thesis_wording_20261023.md` says so). |
| Repository public | `gh repo view MHRSHAB66/fpga-transformer-fault-diagnosis` → `"visibility":"PUBLIC"` (2026-12-23) | |

## 2. Dataset and split

| Claim | Value | Source | Conditions |
|---|---|---|---|
| MAFAULDA size, rate, duration, sensors, six states | 1,951 recordings, 50 kHz, 5 s, 8 channels | MAFAULDA page (fetched 2026-12-23); `src/config.py` (`EXPECTED_COLUMNS`, `MAFAULDA_SAMPLE_RATE`) | Page also lists NI modules at 51.2 kHz; the project uses 50 kHz as stated for the sequences. |
| Recordings per grouped class | 49 / 333 / 498 / 1,071 | MAFAULDA page table (197+301 misalignment; 558+513 bearing) | |
| Split 70/10/20 at recording level, seed 42 | 1,365 / 195 / 391 recordings | `src/config.py`; `docs/DECISION_LOG.md` D003; `artifacts/experiments/transformer_f1_seq256_pool4/kaggle_v3/seq256_pool4/summary.json` (`data_stats`) | |
| Windows per split and class (Table 1) | e.g. train 8,296 / 56,852 / 85,156 / 182,756 | same `summary.json` (`*_class_window_counts`) | 244 windows per recording (95,404 / 391). |
| Test recordings per class 10 / 67 / 99 / 215 | derived | AN: test window counts / 244 | |
| Imbalance 22:1 | 182,756 / 8,296 = 22.03 | AN from the counts; `final-software-training-result` notes `imbalance_ratio=22.03` | |
| Every test recording shares type+severity with a training recording; median speed distance 1.0 Hz | | `docs/reports/paper_readiness_review_20261110.md` §2.1 | SW analysis of file metadata. |
| Normal recall bootstrap 87.2 % [79.9, 93.6] | | `artifacts/results/paper_analysis_20261110/bootstrap_ci.json`; review §2.2 | Recording-level stratified bootstrap, 2,000 replicates, deployed INT10 predictions. |

## 3. Model, training, architecture selection

| Claim | Value | Source | Conditions |
|---|---|---|---|
| Architecture (post-norm, mean pool, LN→32→16→GELU→4 head) | | `src/models/transformer_baseline.py` (lines ~306–360, 566–720) | |
| Parameter count | 9,492 | `docs/architecture_search.md`; `docs/DECISION_LOG.md` D013/D018; recomputed by hand (288+3,168+1,056+128+4,192+64+528+68) | |
| MACs per window | 6,357,568 ≈ 6.36 M | `research/sp03-model-comparison:artifacts/research/SP03_20261218/analysis/E6_hardware.csv` | AN |
| Architecture sweep values (99.66 / 98.19 / 98.28 / 95.84 / 97.46 %) | | `docs/architecture_search.md` §1–2 (sources `artifacts/runs/tuning_*`) | Validation accuracy, L = 1024, max 12 epochs, patience 3, seed 42. |
| 2-layer reference 98.22 % test, macro-F1 97.12 %, normal recall 97.66 % | | `docs/reports/consolidated_results_20261022.md` row A; `artifacts/runs/2layer_baseline/results/metrics.json` | SW, L = 1024; macro-F1 derived from its confusion matrix (footnote in consolidated report). Never deployed. |
| L = 256 model selection (scratch vs warm start, val macro-F1 0.963) | | `.../kaggle_v3/seq256_pool4/summary.json` (`candidates`, `selection_rule`, `test_evaluated_once_after_selection`) | Kaggle T4. |
| Float L = 256 test: 97.65 % / 95.46 % / normal recall 87.3 % | 0.97649 / 0.95455 / 0.87295 | same `summary.json` (`winner_test`) | SW, 95,404 windows. |

## 4. Quantisation

| Claim | Value | Source | Conditions |
|---|---|---|---|
| Symmetric INT10, no zero point, per-tensor weights max-abs/511 | | `src/quantize/integer_model.py` (line ~158), `src/quantize/integer_ops.py` | |
| Calibration 20 training recordings, max-abs/511 | 4,880 windows (20 × 244) | `src/quantize/export_hls_seq256_int10.py` (`CALIB_FILES = 20`, docstring) | |
| Q40 requantisation, round-half-even | | `hls/f1_int10_seq256/vitis/transformer_top_seq256_raw1024_dsp_margin_vote.cpp` (`requant`, `div_round_even`, `SCALE_FRAC_BITS = 40`); `src/quantize/int10_contract.py` | |
| 32-bit accumulators | `acc_t = ap_int<32>` | `hls/f1_int10_seq256/vitis/ap_types.h` | |
| LUT sizes: exp 134, GELU 1,023, rsqrt 256 | | `hls/f1_int10_seq256/vitis/weights_int10.h` (`exp_l0[134]`, `gelu_l0[1023]`, `rsqrt_lut[256]`) | |
| Probability codes in [0, 511] by integer division | | `df_head` in the deployed top (`num * ATTN_QMAX + denom/2) / denom`) | |
| Bit-width sweep: 16–10 bits within 0.25 pp, 8 bits −7.7 pp, imbalance recall 0.66 | float 0.964; int10 0.9638; int8 0.8868 | `kaggle/sweep_multibit/_out/integer_multibit_sweep_F.json`; `docs/DECISION_LOG.md` D014 | **L = 1024 model**, 4,000 stratified **test** windows (historical; disclosed in the summary). |
| Full-test INT10 of the L = 1024 model 97.11 % vs float 97.55 % | | `kaggle/int10_shard/int10_fulltest_combined.json`; consolidated row J | Never deployed. |
| Calibration sensitivity 98.06–98.17 % (canonical 98.098 %) | | `docs/reports/day2_quantization_validation_20261120.md`; `artifacts/experiments/day2_calibration_sensitivity_20261120/` | Validation split, 12/20/40/80 files × 3 seeds; test not run. |
| 12- vs 20-file calibration: 31 net windows, 225 differing predictions | | `docs/reports/consolidated_results_20261022.md` §2.3; `artifacts/results/board_vs_reference_20261022/comparison.json` | |
| float64 reference = Q40 for all reachable accumulators under deployed constants | | `tests/test_int10_numeric_contract.py`; day-2 report | Property of the deployed constants only. |

## 5. Hardware architecture and implementation

| Claim | Value | Source | Conditions |
|---|---|---|---|
| Board / device / tools | MYIR Z-Turn, XC7Z020-1CLG400C, Vitis HLS + Vivado 2020.2, PYNQ 2.4 | memory note `physical-board-first-session`; `docs/reports/end_to_end_real_time_audit.md` header | |
| Version definitions V1–V4 | | `docs/reports/end_to_end_real_time_audit.md` §3 table | |
| Row-wise attention, per-head private K/V, 8-way cyclic partition, two keys per iteration, query-level DATAFLOW, fused K+V, FFN 4 lanes, fabric classifier, `-max_dsp 210` | | deployed top `.cpp` (functions `df_head`, `df_head_all`, `attention0_kv`, `finish_token`, `linear_fixed_lut`, `transformer_core`); `docs/reports/hls_seq256_int10_results.md` §5 | |
| Head-loop unroll gained 2,048 cycles (≈0.01 %); explicit processes 25,762,760 → 9,835,467 cycles (2.6×) | | `docs/reports/hls_realtime_continuation.md` table | EST, L = 1024, XC7Z020. |
| Fused K+V halved prefix (1,966,080 → 983,040 cycles) | | same report, prefix table | EST |
| Weight-ROM replication 382/280 BRAM = 136 % | | header comment of the deployed top (v1 → v3 history) | EST (synthesis hierarchy of variant v1). |
| Figure 3 values 328.64 / 257.63 / 98.35 / 72.13 / 62.30 ms; 14.905 ms; 15.04 ms | cycles 32,863,881 … 1,504,183 | `hls_realtime_continuation.md`; `artifacts/results/seq256_dma_system_dsp_margin_dma16_z7020_20261008/summary.json`; `artifacts/results/seq256_dma_vote_z7020_20261110/hls_reports/transformer_top_csynth.rpt` | EST; script asserts the V3 cycle count is in the report. |
| On-chip preprocessing ≈0.26 ms (3 passes) | 24,622–26,702 cycles | `artifacts/results/seq256_dma_vote_z7020_20261110/hls_reports/raw_ingress_*_csynth.rpt`; `onchip_preprocess.h` header | EST |
| Host vs on-chip preprocessing accuracy 97.7684 % vs 97.7705 % | | consolidated rows C/E and §9 | HW |
| DMA 16 KiB bring-up failure and rebuild | | memory note `physical-board-first-session`; `artifacts/results/seq256_dma_system_dsp_margin_dma16_z7020_20261008/` | HW |
| Vote coding style: +7.3k LUT congested vs +241 LUT / +186 FF | | `docs/reports/paper_readiness_review_20261110.md` §6; `artifacts/results/seq256_dma_vote_z7020_20261110/{first_build_int32_aborted,second_build_flagpick_aborted}/` | PR |
| Table 2, V1: 31,734 LUT, 30,921 FF, 70.5 BRAM, 210 DSP, WNS +0.364 | | `artifacts/results/seq256_dma_system_dsp_margin_dma16_z7020_20261008/vivado_reports/post_route_*.rpt`; consolidated §6 | PR (complete design) |
| Table 2, V2: 36,670 LUT, 36,163 FF, 76.5 BRAM, 210 DSP, WNS +0.167 | | consolidated §9; `docs/reports/onchip_preprocessing_20261109.md` | PR |
| Table 2, V3: 36,911 LUT (69.38 %), 36,349 FF, 76.5 BRAM, 210 DSP, WNS +0.135 | | `artifacts/results/seq256_dma_vote_z7020_20261110/vivado_reports/post_route_utilization.rpt`, `post_route_timing_summary.rpt` (read 2026-12-23) | PR |
| V3 bitstream SHA-256 `d721ebf8…` | | `sha256sum artifacts/results/seq256_dma_vote_z7020_20261110/bitstream/design_1_wrapper.bit` (2026-12-23) = `run_meta.json` of the 100 k run | |
| V4: 36,788 LUT, WNS +0.035 | | `paper_readiness_review_20261110.md` §5 ("On the board") | PR |
| V3 HLS latency 1,502,103–1,504,183 cycles | 15.02–15.04 ms | `transformer_top_csynth.rpt` (V3) | EST/AN bound; assumes unstalled input. |

## 6. Classification results (Table 3, Figure 4)

| Claim | Value | Source | Conditions |
|---|---|---|---|
| INT10 reference (deployed constants) 97.7684 %, macro-F1 95.6539 % | 93,275 correct | consolidated row C | SW, exact board input file. |
| V1 board = reference, logits 95,404/95,404 | | consolidated rows E/F, §2.2; `artifacts/results/board_vs_reference_20261022/comparison.json` | HW 2026-10-08/22. |
| V1 normal recall 87.17 %, macro AUC 0.9991 | | consolidated §8 | SW on physical logits. |
| V2/V3 board 97.7705 % (93,277), logits & class register = C-model 95,404/95,404 | | `artifacts/results/raw_core_board_fulltest_20261111_130927/fulltest_check.json`; script check (pred vs labels = 93,277) | HW, V3 bitstream (deployment `seq256_vote_z7020_20261110`). |
| V2/V3 macro-F1 95.67 %, normal recall 87.21 % | 0.956686 / 0.8721 | `artifacts/results/robustness_20261110/summary.json` (`clean`) | C-model = board. |
| Confusion matrix (Figure 4a) | 284 normal→misalignment (11.6 %) | computed from `raw_core_board_fulltest_20261111_130927/pred.txt` and `fpga_rawinput_testset_20261109/labels.txt` | HW. V1 has 285 (consolidated §8) — different version, do not mix. |
| Continuous-stream vote k = 5: 99.084 %; vote = Python on 95,404; 232 class changes, median 2 / max 4 windows | | same `fulltest_check.json` (`temporal_vote`) | HW, single stream including recording boundaries. |
| Per-recording vote: k=5 99.556 %, normal recall 96.08 % (Figure 4b) | | `artifacts/results/paper_analysis_20261110/temporal_vote.json`; script check | SW analysis of board predictions; first k−1 windows per recording excluded. |
| V3 0 dB: 82.78 % window, 83.94 % vote, macro-F1 62.02 %, normal recall 0.25 % | | `robustness_20261110/summary.json` (`snr0`); review §5 board table; `raw_core_board_fulltest_20261111_*` | HW (board ran 0 dB copy) + C-model. |
| V4 clean 97.40 % / 98.77 % vote / 94.92 % / 96.56 %; 0 dB 90.13 % / 93.84 % / 83.51 % / 88.77 % | | `artifacts/results/robustness_noiseaug_int10_20261111/summary.json`; review §5 board table | HW + C-model. |
| Noise-aug training: SNR ~ U(0, 30) dB in half of the batches | | review §5 | |
| Dead-channel accuracies 80.4 / 76.5 / 77.9 % (underhang axes) | | `robustness_20261110/summary.json` (`dead1..3`) | C-model. |

## 7. Timing (Table 4, Figure 6)

| Claim | Value | Source | Conditions |
|---|---|---|---|
| Window period 20.48 ms, 48.83 windows/s | | `src/config.py`; consolidated §3.1 | AN |
| Native C board loop median 15.05, max 15.15 ms over 250,000 | | `docs/reports/end_to_end_rt_tail_latency_summary.md` | HW, V3, DMA start → result sent (board clock). |
| V3 identity-verified 100,000 windows: median 16.10, p99.9 16.78, max 16.94, 0 misses | | `artifacts/experiments/end_to_end_rt/physical/20261220_122700_v3_stage100k/out/{summary.json,rt_stage_raw.npz}`, `run_meta.json`; audit §8.1; script check (max 16.9405) | HW, release → vote-register read, SCHED_FIFO 50 on CPU1, 4,096 RAM windows cycled, 200 warm-up excluded. |
| FPGA+S2MM stage median 14.96 ms, range 14.80–15.08 ms | | same npz; script check | HW |
| Zero-miss 95 % upper bound 2.1e-4 (dependence-corrected) | | audit §8.1 | AN |
| Historical endurance 1,400,000 windows: median 15.97, p99.9 16.55, max 19.25, 0 misses; 7 h 58 min | | `artifacts/results/raw_core_board_rt_20261111_173322/out/rt_raw.npz`; `reference_check.json`; review §7; audit §2 table; script check (max 19.2496, 0 misses) | HW, release → class read (`done` stamp), RAM windows cycled; **no bitstream hash recorded; logits check cannot distinguish V2 from V3**. |
| Max grows 16.56 → 17.58 → 19.25 ms (100 k L1 [V1] → 300 k → 1.4 M) | | audit §2 findings 3 | HW, different runs/versions; quoted as a trend only. |
| Slowest endurance windows: S2MM-wait stage 18.32 / 18.11 vs median 15.13 ms | "about 3 ms longer" | audit §2 finding 3 | Cause not separable (software vs memory contention). |
| V4 board boundary 30,000: median 16.10, p99.9 16.60, max 16.76, 0 misses | | audit §8.2; `physical/20261220_130305_v4_stage30k/` | HW, hash `35a989a9…`. |
| R0 without real-time scheduling 73 / 30,000 misses | | audit §2 table (R0) | HW, V1 + argmax. |
| End-to-end final: 100,000 windows, median 15.52, p99.9 18.03, max 49.11, 42 misses (0.042 %), bit-exact, no loss | | `docs/reports/end_to_end_rt_tail_latency_summary.md`; `artifacts/experiments/end_to_end_rt_tail_latency/physical/20261220_224054_s4_final_native_c64_udp2_100k/` | HW, contract D: window ready on PC → first-arriving result copy (TCP + 2 UDP) at PC; TCP alone in the same run: 260 misses. |
| Audit 99.6 % late was mostly a GIL timestamp artefact | | `docs/reports/end_to_end_rt_optimization_summary.md` | |
| Causes and fixes (nudge, 2.6 ms wire time, streaming 64-sample chunks, native loop, redundant flows) | | optimisation + tail-latency summaries | |
| Throughput 48.83 results/s in periodic runs; 60.94 windows/s free-running | | optimisation summary; consolidated §3.2 | 60.94 is V1, prepared windows from SD, pipelined loop. |
| ARM Cortex-A9 one core 218.6 ms median (≈14×); two cores ≈8.4–8.7 windows/s | | `docs/reports/cpu_baseline_20261109.md` | HW, identical INT10 C++ (`-O2`), 256 class-balanced windows, logits = board. |
| Vivado vectorless power 0.63 W for the raw-input IP | | review §3 table; `artifacts/results/paper_analysis_20261110/power_estimate_vivado/` | EST, not measured. |

## 8. Extended investigations (Section 7, Figure 7)

| Claim | Value | Source (branch) | Conditions |
|---|---|---|---|
| SP01: 4-tap mean not anti-aliasing; −3.7 dB at 6.25 kHz; 22,021 Hz line → 2,979 Hz; 3 % of line energy kept; present in all 7 sensor channels, coherence 0.86–0.99; class-independent amplitude; probe 99.7 % vs 99.9 % | | `research/sp01-aggregation-spectrum:docs/reports/aggregation_spectral_analysis_20261218.md` §0; results `artifacts/research/SP01_20261218/` | SW, train + validation only. |
| D017 "22 kHz class-discriminative resonance" rationale no longer holds | | same report §0.3, §0.8 | The summary says only that the rationale no longer holds; `docs/DECISION_LOG.md` itself was **not** updated (a D019 entry was proposed, not written). See `review_fa.md`. |
| SP02: val balanced acc 98.00 → 99.37 %, normal recall 95.98 → 98.69 %, single seed, CIs exclude 0; ×1.25 common gain → normal recall 83.7 %; single channel ×0.5/×2 → ≈0 % | | `research/sp02-amplitude-aware:docs/reports/amplitude_aware_transformer_20261218.md` §0 | SW, validation only. |
| SP03 T3b gain-robust: worst case 94.3 %, −0.4 pp clean (99.34 vs 99.76) | | `research/sp03-model-comparison:docs/reports/model_comparison_benchmark_20261219.md` §0.7 | SW, validation, 3 seeds. |
| SP03 clean balanced accuracy: CNN 99.99 ± 0.01 %, T1 98.15 ± 0.39 % | | `…/SP03_20261218/analysis/E1_clean.csv` (`bal_mean_seeds`); script check | SW, validation, 3 seeds. |
| SP03 matched noise 0 dB: T1 85.4, CNN 96.4, LR 94.0, GBDT 96.9 % | | `E2_noise.csv` (`*+noise`, condition 0, `balanced_accuracy`); script check | SW, seed 42. Figure 7 uses spectral+amplitude features for LR/GBDT. |
| SP03 5 % data: T1 73.6, CNN 90.7, LR 94.6 % (GBDT spec_amp 83.9 %) | | `E5_data_efficiency.csv` (fraction 0.05, `balanced_mean`) | SW, 3 runs. |
| CNN 8,948 params, 0.88 M MAC (≈7× fewer than T1) | | `E6_hardware.csv` | AN |
| T1 weakest on unseen highest severity (77.7 %) and speed band (96.0 %) | | SP03 report §0.3 | SW, seed 42. |
| Random split saturates (several models ≥ 99.9 %) | | SP03 report §0.10.5; `E1_clean.csv` | |
| Generalisation: speed band 97.88 %, mid severity 95.74 %, highest severity (normal mid band) 74.09 % / macro-F1 72.42 % | | `paper_readiness_review_20261110.md` §4; `artifacts/results/generalization_20261110/<split>/result.json` | SW, float retraining, single run each. |
| A04/A05: quotient ≤ 511 proven, 367,657,004 pairs; −15.5 % LUT, bit-identical, board 95,404 = canonical, 0/30,000 misses | | `docs/research/claims_evidence_equipment.md` rows 3–4; `artifacts/research/A04_20261113/`, `A05_20261113/` | PR + HW, research bitstream. |
| B04/B04i: +2.7 % LUT, no measurable latency, 0 silent class-changing faults (0/93 and 0/80) | | claims table rows 7c–7d; `artifacts/research/B04_20261114/` | HW, logical transient injection at three sites. |

## 9. Bibliography verification

arXiv/DOI data for [Ling 2024], [Ling 2025], [Vieira 2026], [Jin 2021], [Nascimento 2022], [Kim 2021], [Jacob 2018]
and the MAFAULDA page were fetched on 2026-12-23 (see `references.bib` header). Vaswani 2017, Hendrycks & Gimpel 2016
and Ba et al. 2016 are cited by their standard records. Ling 2025 is in `references.bib` but not cited in the text
(BibTeX omits uncited entries).

## 10. Not used, and why

| Item | Reason |
|---|---|
| "+0.03 pp FPGA vs reference", "46.4 inf/s", "38.9 inf/s", 97.7359 % as hardware reference | Superseded (consolidated report §2.3, §3.4). |
| "Hard real-time verified" wording in 2026-10-24 / 2026-11-10 notes | Downgraded by the 2026-12-20 audit to empirical deadline compliance at the board boundary. |
| "22 kHz bearing resonance" rationale (D017) | Reversed by SP01. |
| Ten-class 96.92 % | Float software only, single seed; not needed for the summary. |
| 1D-ViT / BearingPGA-Net comparison numbers | Seen only through secondary pages in the repository's review; not independently verified. |
| SP03 final held-out test | Protocol not approved; not run. |
