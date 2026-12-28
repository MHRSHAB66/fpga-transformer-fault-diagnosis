# Final Refinement Report (v3 → v4)

Input: `docs/presentation_final_v3/FPGA_Transformer_Final_Presentation_Revised.pptx` (32 main + 23 backup), left unchanged.
Output: `FPGA_Transformer_Final_Presentation_Refined.pptx` / `.pdf` (30 main + 25 backup).

The deck was produced by `build/build_v4.py`, a patched copy of `build_v3.py`; it was not rebuilt from scratch. The following were preserved: the template, the link to Progress-1/-2 (slide 2), the five opening questions (slide 3), the chronology, the problem → decision → evidence narrative, the failed approaches (B7), the HLS section, V1–V4, the board-vs-end-to-end distinction, all v3 backups, English slides and Persian notes.

No FPGA code, model, training run, hardware build or running experiment was touched. Nothing was committed, pushed or merged.

## 1. Slide-by-slide change log

"Notes restructured" applies to every slide. All notes were rewritten in `build/notes_v4.py` in a fixed order: time, main message, what to point at, essential (say aloud), optional, transition, then defense notes.

| v3 | v4 | Status | Reason | Technical change | Visual change | Evidence change |
|---|---|---|---|---|---|---|
| 1–6 | 1–6 | kept | already correct | none | none | none |
| 7 | 7 | modified | the request asked for an "offline → exported integers → integer runtime" explanation | new title "Integer-Only Inference: No Floating-Point Operations at Runtime"; strip Offline (Python, float64) → Exported (INT10 weights · integer biases · Q40 multipliers · integer tables) → Runtime in the PL (integer multiply-add, shift, compare, table lookup only); KPI −0.10 pp | subtitle and source line no longer wrap | `gen_weights_header.py` (`SCALE_FRAC_BITS = 40`); the synthesized top references only `*_q40` arrays |
| 8 | 8 | modified | order of operations had to be explicit and verified | flow INT10 × INT10 → Σ + bias (INT32) → × Mq (Q40, 64-bit product) → round ÷ 2⁴⁰ (ties to even) → clamp ±511 → INT10; worked example (acc −2,600, Mq = 27,487,790,694, y = −65 ≙ −0.13); cards for saturation, residual and rounding | example line no longer wraps | `linear_fixed` in the vote-core `.cpp` (`out = requant(acc + b[o], Mq)`); `integer_model.py` `_linear` |
| 9 | 9 | modified | "narrowest width" overclaimed: INT9 was never tested | title "INT10: The Lowest Tested Width with Acceptable Accuracy"; card states the tested widths 16/14/12/10/8, full-integer mode, N = 1024; the chart covers 40 test recordings; only INT10 was run on the full test (97.11% vs 97.55%) | card empty space removed | bit-sweep report rows |
| 10 | 10 | modified | coverage wording mixed exhaustive and sampled checks | verification table split into three bands: Exhaustive / Sampled / Error vs real functions | steps resized to fit the table | day-2 validation report rows; details in new B24 |
| 11, 12 | 11, 12 | kept | 742 ms is labelled "HLS estimate, N = 1024", as audited | none | none | none |
| 13 | 13 | modified | cross-query overlap must not rest on the pragma alone | title "…Consecutive Queries Overlap in the Schedule"; notes cite the report (latency 7,376, interval 4,453; df_head_all 718 = one head) and the board check (FPGA + S2MM median 14.96 ms vs ≈ 22.5 ms analytical without overlap) | card empty space removed | `dataflow_parent_loop_proc_csynth.rpt` (archived copy) and the audit's FPGA + S2MM row added |
| 14–27 | 14–27 | kept | audited, no defect found | none | none | none |
| 28 | 28 | modified | "bounded" FPGA latency had to state its assumptions | assumptions band: 100 MHz with timing met, window streamed without gaps, no result backpressure, no DMA or memory stall; "not a formal WCET" | chart shortened; "73 late" label no longer overflows | unchanged run sources (B15) |
| 29 | 29 | modified | 42/100,000 is measured at PC reception, not at the display | title "…42 Late Results in 100,000"; card "boundary: window complete → result received by the PC program; GUI and display excluded" | card empty space removed | unchanged (tail-latency report) |
| 30 + 31 + 32 | 30 | merged | target length; the three slides repeated each other | one table Q1–Q5 + Scope: Answer (evidence) / Remains open; research strip SP02 / SP03 / SP04 marked "not on the board"; "Thank you — questions" box | table no longer touches the strip | SP02/SP03 reports (validation only); SP04 `results.csv` (branch, 6d4f63a) |
| B1, B3–B8, B10–B20, B22, B23 | same labels (slides 31–53) | kept | — | none | none | none |
| B2 | B2 (32) | modified | the linear row showed the bias added *after* requantization | `y = clamp(round((Σ q_x q_w + q_b) · M)), q_b = round(b / (s_x s_w)), M = s_x s_w / s_y` | — | — |
| B9 | B9 (39) | modified | SP04 status was out of date | SP04 note: one key per cycle → 150 DSP post-route at 100 MHz, not on the board (B25) | — | SP04 README, commit 28ff5af |
| B21 | B21 (51) | modified | SP04 status was out of date | SP04 row: C3 150 DSP with timing met; caps 120/100 fail timing | — | SP04 `results.csv` |
| — | B24 (54) | new | slide 10 needs a precise coverage reference | table per check: coverage, kind (exhaustive / sampled / end-to-end), result | — | day-2 validation and numeric-contract reports |
| — | B25 (55) | new | slide 31 asked for SP04 status | builds V3 deployed / C3 (cap 210) / C3 cap 120 / cap 100 / V3 source cap 180: DSP, LUT, FF, BRAM, WNS, HLS latency, status | — | SP04 `results.csv` (research/sp04-dsp-resource-optimization @ 6d4f63a) |

Absolute slide numbers of all backups moved two places earlier, because of the 30–32 merge. Every cross-reference uses B-labels, which did not change. No text refers to an absolute slide number above 30 (checked with grep).

## 2. Audit results for the requested points

- **Runtime integer-only (slide 7):** confirmed. Scales and multipliers are computed offline in float64. The header also keeps `double` copies for documentation and the C-model, but the synthesized top uses only the integer `*_q40` arrays.
- **Requant order (slide 8):** confirmed against code. The bias is added inside the INT32 accumulator before rescaling. Saturation happens once, after rounding. The accumulator bound < 2³¹ is covered by the tests.
- **INT10 (slide 9):** the selection was made on test data, not validation. The slide wording ("lowest tested") and the defense guide state this.
- **Coverage (slide 10, B24):**
  - Exhaustive: requant up to the worst-case accumulator bound, residual add on all 1,023² pairs, every table entry.
  - Sampled: LayerNorm 15,000 rows, softmax 106 rows, one head 11 cases.
  - Whole model: 95,404 windows bit-exact against the C-model.
- **DATAFLOW (slide 13):** the archived report gives the parent-loop total as 1,142,892 cycles, which is exactly 255 × 4,453 + 7,376 + 1. Sequential execution would take 256 × 7,378 ≈ 1.89 M cycles. The overlap is therefore in the schedule itself, not only in the pragma, and the board timing agrees. 1,142,892 / 256 ≈ 4,464, which explains the "4,464-cycle interval" in the SP04 README: it is an average including pipeline fill, not a different interval.
- **742 / 62 / 15 ms:**
  - 742.5 and 62.3 ms are HLS estimates for the same N = 1024 model.
  - 14.9 ms is the HLS estimate for the retrained N = 256 model; the board's FPGA + S2MM median is 14.961 ms.
  - Slide 16 states that 62.3 → 14.9 ms is a change of model (4.2×), not 16×.
- **Slide 28/29 wording:** slide 28 states that no deadline misses were *observed* at the board boundary under controlled scheduling, and lists the conditions. Slide 29 calls the PC path soft real time. No slide uses the phrase "hard real time".
- **SP02, SP03 gain augmentation, SP04 (slide 30, B21, B25):** all are research, not deployed.
  - SP02 and SP03: validation only.
  - SP04 C3: post-route with timing met, C-sim 41/41, no board run.

## 3. Final counts and duration

| Item | Value |
|---|---|
| Main slides | 30 |
| Backup slides | 25 (B1–B25) |
| Slides with Persian notes | 55 / 55 |
| Spoken words, main slides (essential + transition) | 2,212 |
| Planned duration | 24 min 53 s: 110 words/min plus pointing time per slide; ≈ 27 min at 100 words/min |
| Checkpoints | end of slide 10 ≈ 8 min; end of slide 20 ≈ 16.5 min |

Time per section (seconds):

| Section | Slides | Time (s) |
|---|---|---|
| Opening | 1–3 | 111 |
| Requirement and model | 4–6 | 155 |
| Integer inference | 7–10 | 225 |
| HLS | 11–18 | 402 |
| System and validation | 19, 20, 26, 27 | 173 |
| V1–V4 | 21–25 | 237 |
| Real time | 28–29 | 139 |
| Conclusion | 30 | 51 |

The optional parts of the notes are not counted in these times.

## 4. Uncertainties

1. The cause of the Normal-recall drop at N = 256 (99.3% → 87.2%) is unexplained. SP01 showed the D017 rationale does not hold (B23).
2. INT10 was chosen on test data; INT9 was not tested.
3. Bitstream identity of V2/V3 board runs before 2026-12-20 was not recorded by hash (B15 "not recorded").
4. The PC-side tail-latency cause (42/100,000) is suspected in the receive path but not confirmed.
5. Why the Z-Turn board was chosen over the lab EBAZ4205 is not recorded beyond the resource argument (B11).
6. The SEQ = 256 adoption (Sep 2026) has no decision-log entry, and there is no record that its per-class acceptance rule was evaluated at the time (B23).
7. Power was not measured; only the Vivado estimate (2.35 W, V2) exists.

## 5. Missing assets

- **Board photograph:** slide 20 keeps a red "PLACEHOLDER — ASSET NEEDED" box. Insert the photo before the defense.
- **HLS project reports:** the reports are untracked in the repository. The deck cites archived copies in `assets/hls_reports_vote_core_seq256_rawvote1024/` (SHA-256 in `SHA256SUMS.txt`).
- **Research branches:** SP02, SP03 and SP04 are not merged into `main`. Their evidence is cited at branch and commit (see `SLIDE_EVIDENCE_MAPPING.md`).

## 6. Decisions made without explicit guidance

- **30 main slides instead of 26–28.** Only v3 30–32 were merged. Merging the integer slides 7–8 or the two real-time slides 28–29 would have removed the requested explanations.
- **Speech rate of 110 words/min plus pointing time.** The 100 words/min estimate (≈ 27 min) is also reported.
- **B24 and B25 appended at the end,** so the B1–B23 labels used by the notes and the defense guide stay stable.
- **The DATAFLOW cycle-count identity** (§2) is added to the defense guide (Q13) but not to slide 13. It strengthens the existing claim, and adding it would have meant one more rebuild of a finished slide.
- **Slide 30 answers each question with one evidence pointer.** Details move to the notes and backups.

## 7. QA limitations

- Rendering was done only with Microsoft PowerPoint (COM, 1600 × 900 PNG); there was no projector test and no LibreOffice check.
- The PNG renders were inspected by eye; there is no automated overlap detection besides the font-size and position checks in `VISUAL_QA_REPORT.md`.
- Persian notes were not checked in PowerPoint Presenter View; the RTL paragraphs were written with python-pptx.
- Timing is computed from word counts and has not been rehearsed.
- `SLIDE_EVIDENCE_MAPPING.md` resolves every entry to a file, line and branch (113 rows, 0 unresolved), but whether each line supports its claim was judged manually.
