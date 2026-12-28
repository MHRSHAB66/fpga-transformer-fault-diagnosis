# Presentation Revision Report (v3)

**Input:** `docs/presentation_final_v2/FPGA_Transformer_Final_Presentation_Draft.pptx` (33 main + 11 backup), kept unchanged.
**Output:** `docs/presentation_final_v3/FPGA_Transformer_Final_Presentation_Revised.pptx` and `.pdf` — **32 main + 23 backup slides**, planned essential speaking time **27 min 50 s** (computed from the time attached to each slide's note, not from the slide count).
**Date:** 2026-12-25. No experiment, training run, HLS/Vivado build or board run was started. No file outside `docs/presentation_final_v3/` was modified. Nothing was committed or pushed.

Note on the previous presentation: `FPGA_Fault_Diagnosis_Progress-1.pptx` and `FPGA_Fault_Diagnosis_Progress-2.pptx` are byte-identical (SHA-256 `1198f37f…3a34`), so both drafts start from the same point.

## 1. Narrative structure

| Draft (v2) | Revised (v3) |
|---|---|
| Topic order: recap → model → numerics → HLS → system → versions → verification → real time | Problem → decision → evidence order, driven by five open questions (slide 3) that are answered in sequence and closed on slide 30 |
| Slide 4 "From Open Questions to Outcomes" revealed every result up front | Removed. Questions are posed without answers; each answer appears after its problem has been explained |
| Dense dated timeline (slide 5) | Removed from the main path. The chronology lives in the notes and in the decision-time vs later-evidence boxes on slide 16 (`PROJECT_EVOLUTION_TIMELINE.md` in v2 remains valid) |
| Verification and real-time results collected at the end | Each solution is followed by its measured result: INT10 → −0.44 pp (9); K banking → II 4→1 (12); DATAFLOW → interval 4,453 vs latency 7,376 (13); aggregation → 14.9 ms and the normal-class cost (16); V1 → bit-exact logits (20); V2 → +4.9 k LUT, 0 DSP (22); V3 → 99.08% and decision delay (23); V4 → clean/noisy trade-off (24). A consolidated verification and real-time block (26–29) remains |
| Architecture shown only in backup B1 | Full inference path with dimensions on main slide 5; reused as an orientation strip on slides 7, 10–13 and 15, and mapped onto hardware on slide 17 |
| System diagram on one slide only | One PC / PS / PL picture (slide 19) plus one compact "PC role + PL contents" view reused for V2, V4 and the V1–V4 comparison (slides 21, 24, 25), with the changed block outlined in orange |

## 2. Slides removed, merged, added, redesigned

| v3 slide | Status | Origin in v2 |
|---|---|---|
| 1 Title | kept | 1 |
| 2 Where we left off | merged | 2 + 3 |
| 3 Five open questions | **new** | replaces 4 |
| 4 Deadline | redesigned (measured board stages, definitions of latency / throughput / II) | 6 |
| 5 Architecture | **new main slide** | B1 content |
| 6 One layer | redesigned (corrected MAC composition chart) | 7 |
| 7 Integer-only | redesigned | 8 |
| 8 Requantization | **rewritten**: illustrative worked example, no implementation constants | 10 |
| 9 INT10 | corrected claims | 9 |
| 10 Nonlinear blocks | simplified (constants moved to B4) | 11 |
| 11 First HLS core | redesigned | 12 |
| 12 Memory and banking | merged and redesigned (II staircase diagram) | 13 + part of 14 |
| 13 DATAFLOW | **new**: Gantt chart and verified per-query numbers | part of 14, 19 |
| 14 Campaign | redesigned (campaign + floor on one slide) | 14 + 16 |
| 15 Aggregation | redesigned (options, 4-sample example, correct factors) | 16 + 17 |
| 16 Aggregation result | **new** model evolution table; decision-time vs later evidence | 17, 18 |
| 17 Final core | redesigned with verified schedule | 19 |
| 18 HLS → bitstream | **new** (implementation flow, estimate vs routed, DSP margin) | part of 20 |
| 19 System | redesigned with AXI interface table | 21 |
| 20 V1 on the board | redesigned | 22 |
| 21–22 V2 | split into path and timing closure (radix-4 diagram) | 24 |
| 23 V3 | redesigned (vote sequence example, recall chart, delay) | 25 |
| 24 V4 | redesigned (latest identity-verified timing added) | 26 |
| 25 Versions | redesigned with the same compact diagram ×4 | 23 + 20 |
| 26 Verification | redesigned; "no co-simulation" stated | 27 |
| 27 Results | redesigned with balanced accuracy and false alarms | 28 |
| 28 Real time at the board | redesigned; identity and assumptions stated | 29 |
| 29 End to end | **corrected** | 30 |
| 30 Answers | **new** | 31 |
| 31 Limitations and next steps | **corrected** | 32 |
| 32 Questions | kept | 33 |
| removed from the main path | v2 slides 5 (timeline), 15 (failures → B7), 18 (SP01 → note of 16, B21), 20 (resources → 25, B10) | |

**Backups:** v2's 11 backups became 23. New: B2 scale propagation, B3 verified rounding table, B4 nonlinear sizes and widths, B5 MAC counts, B7 failed attempts, B8 per-module HLS schedule, B9 post-route DSP map, B12 AXI/DMA contract, B13 split and class distribution, B15 run table with identity, B16 latency breakdown and ARM baseline, B17 voting protocols, B18 noise / dead sensor, B21 research status.

## 3. Technical corrections

| Draft claim | Problem | Revised |
|---|---|---|
| "89% of the remaining MACs are attention" (v2 slide 7) | ambiguous: it is the two N²-dependent products only | "88.6% of the MACs are the two N²-dependent products (QKᵀ, weights·V)", composition chart: projections 4.2 M and FFN 4.2 M shown separately. MAC distribution, not parameters (slide 6, B5) |
| "INT10: no measurable loss" (v2 slide 9) | the full test shows −0.44 pp | "−0.44 pp (97.11 vs 97.55%, N = 1024 model)" |
| "HLS ap_int<10>: any width is equally easy to build" (v2 slide 9) | width affects resources, mapping and timing | removed; "10-bit storage and buses instead of 16; not compared with an INT16 build"; notes explain that 10×10 and 16×16 both fit one DSP48E1 |
| "requant … round, ÷2⁴⁰, ties to even" presented as the single rule (v2 slide 10) | different blocks round differently | slide 8 states that rounding differs by block; B3 lists every operation, verified against code: V1 PC `np.round` (ties to even), V2 mean `(S1+512)>>10` (half up), V2 quantization half away from zero on the magnitude, aggregation half away from zero, requant / residual / LN ties to even, softmax half up, table lookups none, rsqrt shifts truncate |
| "only the FPGA core (15.0 ms) is bounded by its schedule" (v2 slide 29) | assumptions missing | slide 28: "the 15.0 ms HLS schedule assumes 100 MHz timing met and no stream stalls"; the measured FPGA stage spread (14.96–15.08 ms) is shown |
| "99.6% came from Python timestamps (GIL), not from the system" (v2 slide 30) | overstated: real delays existed | "part was client timestamping (GIL); same-clock bound: ≥ 15.1% truly late" (between 4,533 and 29,866 of 30,000) |
| "Sensor/ADC into PL with a hardware alarm → formal bound" (v2 slide 32) | an alarm in PL does not by itself establish hard real time | "alarm in PL = prerequisite for a worst-case analysis, not a guarantee" (slide 31 source and notes) |
| "Gain augmentation … not started" (v2 slide 32) | SP03 trained per-channel gain augmentation (T3b) in software | "per-channel gain augmentation — software, validation only" (slide 31; notes: worst-gain 68.7 → 94.3%) |
| DATAFLOW described generically | needed verification | verified from the Vitis reports of the vote core: per-query latency 7,376, interval 4,453 (cross-query overlap); df_head_all 718 = one head (concurrent heads); head loops 128 trips at II = 1 (two keys per iteration). V1 project shows the same numbers |
| "first full syntheses hung" | the log says "stopped after 20 minutes with no report" | "no report" wording kept in notes; not on the slide |
| V1 deadline evidence presented as the strongest | newer identity-verified runs exist | slide 28 headlines V3 0/100,000 and V4 0/30,000 with recorded bitstream hashes (Dec 20); the 1.4 M run is labelled "no hash" |

## 4. Claims updated with newer evidence

- Final-core per-module schedule (slides 13, 17, B8) from the local Vitis project reports `seq256_rawvote1024/sol1/syn/report/` (untracked; the cited reports were copied with SHA-256 into `assets/hls_reports_vote_core_seq256_rawvote1024/`).
- Board stage breakdown (slide 4, B16) and V4 timing (slide 24) from the end-to-end audit, branch `research/end-to-end-real-time` @ 0c545cf.
- SP04 C3 post-route numbers (B9, slide 31) from branch `research/sp04-dsp-resource-optimization` @ 28ff5af (committed 2026-12-25): 150 DSP, 27,765 LUT, WNS +0.297 ns; no board validation yet.
- SP03 gain augmentation (slide 31) from `docs/reports/model_comparison_benchmark_20261219.md` (validation only).
- Balanced accuracy 95.42% and fault detection 99.80% (slide 27) computed from the board confusion matrix in `final_figures_20261109/figure_data.json`.
- AXI port names (slide 19) from `hls/f1_int10_seq256/vitis/run_seq256_dma_system_dsp_margin_vote.tcl` (M_AXI_GP0, S_AXI_HP0).

## 5. Layout and white space

- Body text raised from 8–9.5 pt to 12–14 pt, with titles at 20 pt and chart labels at 10–11 pt, on the template's 10 × 5.625 in canvas. 14 pt here equals about 19 pt on a 13.33 in slide; 12 pt equals 16 pt. The template canvas, masters and embedded fonts were kept, so the canvas was not enlarged.
- Takeaway bars removed: titles are now message titles, which gives back about 0.4 in per slide.
- Content fills 0.5–9.5 in horizontally and 1.1–5.0 in vertically on every content slide. Small floating blocks were enlarged (charts on 6, 9, 14, 24, 28; tables on 16, 19, 27).
- Text-heavy explanations were replaced by diagrams: II staircase (12), DATAFLOW Gantt (13), radix-4 product (22), vote sequence (23), memory grid (12), measured timeline (4).
- Two visual QA passes plus a final render (see `PRESENTATION_VISUAL_QA.md`).

## 6. Consistent visual language

| Concept | Colour |
|---|---|
| input data and preprocessing | slate blue `5F769F` |
| Transformer computation | deep purple `281538` |
| FPGA programmable logic | gold `F1C232` |
| ARM processing system, PC | light blue `83B6E3` |
| memory and communication interfaces | grey `999999` |
| classification output | green `3F7F3A` |
| newly introduced block | orange outline `D9730D` |
| limitation, failure, deadline | red `C0392B` |
| quantization / LayerNorm | brown `8C6C35` |
| versions | V1 slate, V2 light blue, V3 gold, V4 brown |

## 7. Information moved to backups

Q40 constants and widths (B2–B4), exhaustive MAC table (B5), every HLS variant (B6), failed attempts (B7), per-module schedule (B8), DSP map (B9), all builds (B10), XC7Z010 (B11), AXI/DMA contract (B12), dataset split (B13), bit-exact evidence and calibration discrepancy (B14), all deadline runs and statistical bounds (B15), latency breakdown and ARM baseline (B16), voting protocols (B17), noise and dead sensors (B18), stricter splits (B19), end-to-end steps (B20), research status (B21), accuracy ledger (B22), SEQ=256 acceptance (B23).

## 8. Claims that remain uncertain

- The cause of the normal-class recall drop from N = 1024 to 256 is unexplained. The pre-set acceptance rule failed and no record shows it was checked (slide 16, B23).
- The INT10 width was selected on a 4,000-window subset of the test split.
- The bitstream identity of the V2/V3 runs before 2026-12-20, including the 1.4 M run, is asserted, not recorded.
- The cause of the PC-side tail delays is suspected (PC receive path) but not confirmed.
- The reason the MYIR Z-Turn was used instead of the lab's EBAZ4205 is not recorded in the repository.
- The exact date the SEQ = 256 change was authorized is not recorded (late September 2026).
- Small discrepancy: the SP04 README gives the per-query interval as 4,464 cycles, while the HLS reports of the vote-core project show 4,453. The deck uses the report value.

## 9. Unresolved limitations of the deck

- Board photograph still missing (red placeholder on slide 20).
- The per-module HLS reports come from an untracked local Vitis project. They are archived here, but the project folder itself is not under version control.
- End-to-end, SP01, SP03 and SP04 evidence lives on research branches that are not merged into `main`.
- Persian notes were written for about 110–120 words per minute. Rehearse once with a timer; optional parts are marked.
