# SP04: DSP resource optimization, design-space exploration

**Branch:** `research/sp04-dsp-resource-optimization`, from `main` @ f9720eb.

**Status: read-only audit done; no HLS, Vivado or board experiment has been started.** Every
build below waits for owner approval.

## 1. Verified baseline (V3, deployed)

| Item | Value | Kind | Source |
|---|---|---|---|
| Device | xc7z020clg400-1 (MYIR Z-Turn) | — | build reports |
| Toolchain | Vitis HLS / Vivado 2020.2 (G:/Xilinx) | — | `tools/build_raw_core.ps1` |
| HLS top | `transformer_top_seq256_raw1024_dsp_margin_vote.cpp` (commit b31d485) | — | `artifacts/results/seq256_dma_vote_z7020_20261110/README.md` |
| Clock | 100 MHz (FCLK_CLK0) | — | system TCL |
| HLS latency | 1,502,103–1,504,183 cycles (15.02–15.04 ms); core 1,477,461 | HLS estimate | `hls_reports/transformer_top_csynth.rpt` |
| HLS DSP | 156 | HLS estimate | same |
| DSP constraint | `STEPS.SYNTH_DESIGN.ARGS.MAX_DSP 210` on the transformer IP OOC synth run | — | `run_seq256_dma_system_dsp_margin_vote.tcl:106` |
| Post-route DSP | **210 / 220** | post-route | `vivado_reports/post_route_utilization.rpt` |
| Post-route LUT / FF / BRAM | 36,911 (69.4 %) / 36,349 (34.2 %) / 76.5 tiles (54.6 %) | post-route | same |
| WNS / WHS | **+0.135 ns** / +0.007 ns, all constraints met | post-route | `audit/v3_timing_summary.rpt` (re-reported from the routed checkpoint) |
| Bitstream | `d721ebf8…` (board-verified, 95,404 / 95,404 logits = C-model) | physical | board evidence 2026-11-11 |
| Board processing (native loop, DMA start → result) | median 15.05 ms, max 15.15 ms over 250,000 windows | physical | `artifacts/experiments/end_to_end_rt_tail_latency/` |

**History of the DSP margin.** The earlier uncapped build used **220 / 220** DSP (WNS
+0.280 ns). `-max_dsp 210` moved 10 DSPs into fabric: +795 LUT, +286 FF, WNS → +0.036 ns
(`docs/reports/hls_seq256_int10_results.md` §5). So Vivado wants more DSPs than HLS
estimates (156), because wide multipliers split into several DSP48E1 slices. Besides the cap,
the only DSP-saving source change so far is `bind_op impl=fabric` in the classifier.

## 2. Post-route DSP map of V3

Re-reported from the routed checkpoint, `audit/`:

| Region | DSP | Narrow 10 × 10 MACs | Wide multipliers |
|---|---:|---:|---:|
| Attention heads (4 × 40) | **160** | 128 | 32 |
| `finish_token` (FFN + LayerNorm + residual) | 27 | 8 | 19 |
| Core rest (projections, classifier) | 13 | 5 | 8 |
| Attention wrapper (`df_attn`, q / out projections) | 6 | 2 | 4 |
| LayerNorm (outside `finish_token`) | 4 | 0 | 4 |
| Raw-input normalization, DMA, PS | 0 | 0 | 0 |
| **Total** | **210** | **143** | **67** |

- The 67 wide-multiplier DSPs belong to 27 requantization/scale multipliers (23 × 32,
  33 × 33, 33 × 29, …): 19 use 2 slices, 7 use 4, and 1 uses 1.
- **Critical timing paths:** inside the attention heads (requantization rounding
  `abs_remainder → select`), slack +0.135 ns; then raw-input normalization, +0.28–0.30 ns.
- **Latency structure:**
  - the per-query DATAFLOW interval is 4,464 cycles = `finish_token` (4,452);
  - attention per query is only 2,853 cycles (`df_attn`), with each head 718 cycles;
  - attention is therefore **not** on the critical latency path.

## 3. Candidate experiments (proposed; none started)

| ID | Change | Expected DSP | Expected latency | Bit-exact | Risk |
|---|---|---|---|---|---|
| B1–B3 | `MAX_DSP` 200 / 180 / 160 on the IP OOC synth only (no source change) | as constrained, if Vivado honours it | unchanged (same RTL) | yes by construction (same RTL; the mapping changes) | LUT ↑, WNS ↓ (220 → 210 already cost 0.24 ns) |
| **C3** | Attention heads at **1 key / cycle** (score, softmax, context loops; HD = 8 lanes kept) | heads 160 → ≈ 80, total ≈ 130 | heads 718 → ≈ 1,400 cycles; `df_attn` ≈ 3.5 k < `finish_token` 4,452, so **the interval is unchanged**; +≈ 0.7 k cycles of fill once | **yes**: same integer ops, only the summation order; 32-bit accumulators cannot overflow (≤ 66.8 M < 2³¹) | low–medium; halves the dividers too, which sit on the critical rounding path |
| C1 | `bind_op impl=fabric` for the wide requant multipliers in `finish_token` / LayerNorm / core (35 DSPs) | −≈ 35 | unchanged if pipelined | yes (same operation) | LUT +≈ 8–10 k (a 33 × 33 multiplier is ≈ 1 k LUT); timing |
| C2 | `ALLOCATION` sharing of requant multipliers inside `finish_token` | −≈ 5–15 | `finish_token` is the interval: **+latency** | yes | likely unacceptable latency; check with csynth only |
| C5 | C3 + B-sweep (and C1 if needed) | ≈ 100–130 | unchanged | yes | combined |
| H | XC7Z010 | — | — | — | **infeasible by LUT**: V3 uses 36,911 LUT vs 17,600 available (also BRAM 76.5 vs 60 tiles), independent of DSP |

## 4. Cost

| Step | Duration (measured on V3) |
|---|---|
| HLS csim + csynth + export | ≈ 4 min |
| Transformer IP OOC synthesis | ≈ 13 min |
| Implementation (opt 2.5 + place 12 + phys-opt 1 + route 8.4 + bitstream 2 min) | ≈ 27 min |
| One full system build | ≈ 45–50 min |
| B-sweep, synthesis only | ≈ 15 min per point |

Board validation per candidate: golden 41 + 1 k + 10 k windows ≈ 6 min; full test
95,404 ≈ 35 min; a 100 k timing run ≈ 36 min.

## 5. Blocker: disk space

| Drive | Free |
|---|---|
| G: | **168 MB** |
| C: | **295 MB** (Windows %TEMP%, used by Vivado) |

A system build needs ≈ 0.4 GB of project plus IP cache and temporary files (several GB peak).
**No build can run** until space is freed. Old reproducible research build projects in `tmp/`
take ≈ 4 GB (`tmp/vb04*`, `vb03`, `vq02`, `vb02`, `vraw`, `vna`, `vdq9`, `vp8u`;
0.33–0.41 GB each). Their reports are already archived in `artifacts/`. Deleting them needs
owner approval. `tmp/vvote` (the V3 routed checkpoint) must be kept.

## 6. Recommended order (after approval and free space)

1. **C3 csynth only** (≈ 4 min): confirms the DSP estimate and that the interval stays at
   ≈ 4,464 cycles. Then csim, bit-exact on the golden vectors.
2. **C3 full build** at the default cap (≈ 50 min): post-route DSP, LUT and WNS.
3. **B-sweep on C3** (synthesis only: e.g. 120 / 100), then implementation of the best point.
4. B1–B3 on the unchanged V3 (synthesis only) as the constraint-only reference.
5. C1 only if 3–4 leave a reason.
6. Board validation of the best 1–2 bitstreams. This needs approval: it loads new overlays.
   Golden → 10 k → full test → 100 k.

Estimated total: ≈ 4–6 h of builds plus ≈ 2 h of board time.

## Audit evidence

`audit/`:
- routed-checkpoint DSP cell list;
- hierarchical utilization (gz);
- timing summary;
- worst-path excerpt;
- the report TCL;
- the checkpoint SHA-256.
