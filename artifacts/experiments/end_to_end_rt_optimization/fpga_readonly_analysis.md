# Phase J: FPGA latency, read-only analysis (ANALYTIC; nothing synthesized)

Sources:
- V3 top `artifacts/results/seq256_dma_vote_z7020_20261110/hls_reports/transformer_top_csynth.rpt`
- V3 post-route `vivado_reports/post_route_{utilization,timing_summary}.rpt`
- core breakdown from the B04 research build (`artifacts/research/B04_20261114/b04_build/hls_reports/transformer_core_csynth.rpt`);
  its core is 1,479,894 cycles vs 1,477,461 for the deployed core (+0.16 %), so its loop structure stands in for it
- source `hls/f1_int10_seq256/vitis/transformer_top_seq256_raw1024_dsp_margin_vote.cpp`
- earlier latency study `docs/reports/hls_realtime_continuation.md`

## Where the 15.02–15.04 ms go (100 MHz)

| Part | Cycles | ms | Evidence |
|---|---|---|---|
| raw ingress (z-score, INT10, 4:1 aggregation) | 24,622–26,702 | 0.25–0.27 | top report |
| input projection (loop 243, II = 1, 65,536 trips) | 65,545 | 0.66 | B04 core loop table |
| K/V projection (loop 488/489: 8,192 × 30 cycles; inner 16-trip pipeline, outer not pipelined) | 245,760 | 2.46 | B04 core loop table |
| **query-level DATAFLOW region (256 queries)** | **1,142,893** | **11.43** | B04 core instance table |
| other loops + classifier + vote | ~25,000 | 0.25 | |

- The DATAFLOW interval per query is 1,142,893 / 256 = 4,464 cycles. This equals the per-token
  `finish_token` cost (FFN 32→64→32 with two layernorms, 4,452 cycles; measured in the weekly-12
  study), not the attention.
- For SEQ = 256, the five softmax passes per head cost about 5 × 128 cycles plus overhead (keys
  read 2 per cycle), well below 4,464. **`finish_token` is the bottleneck of 76 % of the
  inference time.**

## Resources and margins (V3 post-route)

| Resource | Used | Available | % |
|---|---|---|---|
| LUT | 36,911 | 53,200 | 69 |
| FF | 36,349 | 106,400 | 34 |
| BRAM tiles | 76.5 | 140 | 55 |
| DSP | 210 | 220 | **95** |

- Post-route WNS +0.135 ns at 100 MHz, which is very little headroom.
- HLS estimated a clock of 7.70 ns, but post-route timing is what limits it.

## Candidate optimizations (none applied; each needs your approval and a new HLS + Vivado run)

| # | Change | Expected benefit (analytic) | Evidence | Effort | Resources | Timing risk | Bit-exact |
|---|---|---|---|---|---|---|---|
| J1 | Flatten the K/V projection nest (pipeline over (r, o, i) instead of a refilled inner pipeline) | removes about 14 fill/drain cycles per (r, o): 245,760 → about 131,000 cycles, **≈ −1.1 ms** | 30 cycles per 16-trip iteration in the loop table | low (pragma / loop restructure) | ≈ 0 DSP (same 4 MAC lanes) | low–medium | yes: integer sums, same per-output order |
| J2 | Flatten the two FFN `linear_fixed_u4` output loops in `finish_token` (and pipeline the layernorm loops) | if `finish_token` reaches about 1,500–2,500 cycles, the DATAFLOW interval becomes max(attention ≈ 700–1,000, finish) → **≈ −5 to −7 ms** (upper estimate) | interval = `finish_token` (above); per-output refill of 8–16-trip pipelines | medium | same MAC lanes; more muxing/LUT; possibly DSPs for requant | **medium–high** (WNS +0.135 ns; the 2020.2 scheduler has hung on comparable restructurings, recorded in memory/notes) | yes, if the integer accumulation order inside each output is kept (or since the sums are exact integers, any order without saturation) |
| J3 | 125 MHz clock | −20 % on everything (≈ −3 ms) | HLS estimate 7.70 ns | low to try, high to close | none | **high** (post-route WNS only +0.135 ns at 10 ns) | yes |
| J4 | More key-lane parallelism in attention | none at SEQ = 256 (not the bottleneck) | interval = `finish_token` | — | — | — | — |

## Assessment

- **Reaching 12–13 ms is plausible** with J1 alone (≈ 13.9 ms) or J1 + J2 (possibly below 10 ms).
  These are analytic estimates from loop trip counts, not synthesis results. J2's real gain
  depends on what the scheduler achieves inside `finish_token`, which no available report
  breaks down at SEQ = 256.
- DSP usage is at 95 %. Any change that needs more DSPs competes with the margin that the
  "dsp_margin" build created to close timing.
- **Is it necessary?** Only if the end-to-end budget cannot be met in software. See the main
  report: with the board path at about 16.1–16.3 ms, the end-to-end margin is decided by the
  network and PC, not by the FPGA.
