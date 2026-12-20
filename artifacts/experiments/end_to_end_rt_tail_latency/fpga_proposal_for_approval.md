# Phase G: FPGA latency reduction (ANALYTIC; proposal for approval, nothing synthesized)

Read-only basis:
- the previous analysis (`artifacts/experiments/end_to_end_rt_optimization/fpga_readonly_analysis.md`);
- the V3 HLS / post-route reports;
- the B04 core loop table;
- `hls/f1_int10_seq256/vitis/transformer_top_seq256_raw1024_dsp_margin_vote.cpp`.

## Is it justified now?

**No, not for the current deadline.** Measured board path with the native runtime (Phase 2):

| Stage | Median | p99.9 |
|---|---|---|
| last chunk received → result sent | 15.05 ms | 15.075 ms |
| FPGA + S2MM | 14.96 ms | — |

All remaining deadline misses come from rare system/network stalls of 3–25 ms, not from the
deterministic FPGA time. Shaving 2–3 ms off the core would:
- add margin against stalls of up to about +2–3 ms;
- not remove a 10–15 ms stall;
- consume scarce DSPs and timing slack.

Spend effort on stall removal first.

## Bound of the current core (what may be claimed)

- **15.02–15.04 ms (1,502,103–1,504,183 cycles at 100 MHz),** from the HLS schedule.
- It holds only if the ap_clk is 100 MHz (FCLK, from the PS PLL), post-route timing is met
  (WNS +0.135 ns), the input AXI-Stream supplies one word per cycle without stalls (MM2S from
  DDR through HP0), and the output stream is accepted without backpressure (S2MM armed before
  MM2S, as the drivers do).
- DDR/HP-port contention and DMA descriptor latency are **outside** the HLS bound. They are
  measured instead: MM2S median 0.085 ms, p99.9 0.108 ms with the native runtime.

## Candidates (if a margin increase is ever wanted)

| # | Change | Cycles saved (est.) | Latency | DSP | BRAM | LUT/FF | Timing risk | Bit-exact | Effort |
|---|---|---|---|---|---|---|---|---|---|
| G1 | Flatten the fused K/V projection nest (one pipeline over r, o, i; II = 1) | ≈ 115 k (245,760 → ≈ 131 k) | **≈ −1.1 ms** | 0 | 0 | small (+ loop control) | low–medium | yes (integer sums, per-output order kept) | 1–2 days + one build |
| G2 | Flatten the two FFN `linear_fixed_u4` output loops and pipeline the layernorm loops in `finish_token` (the per-query DATAFLOW interval, 4,464 cycles, is set by `finish_token`) | up to ≈ 500–750 k if the interval drops to ≈ 1.5–2.5 k cycles | **≈ −5 to −7 ms (upper estimate)** | 0 if the MAC lanes stay 4; requant multipliers already DSP | 0 | + several k LUT (muxing) | **medium–high**: WNS +0.135 ns; the 2020.2 scheduler has hung on similar restructurings | yes if the integer accumulation is exact (no saturation inside the sums) | 3–5 days + builds |
| G3 | 125 MHz clock | −20 % of everything (≈ −3 ms) | ≈ −3 ms | 0 | 0 | 0 | **high** (WNS only +0.135 ns at 100 MHz) | yes | build only, but likely fails timing |

Resource head-room (V3 post-route):

| Resource | Used | Available |
|---|---|---|
| LUT | 36,911 / 53,200 (69 %) | ≈ 16 k free |
| DSP | 210 / 220 (95 %) | 10 free |
| BRAM tiles | 76.5 / 140 | — |

More attention parallelism is **not** useful at SEQ = 256 (attention is not the per-query
bottleneck) and DSPs are nearly exhausted.

## Proposal (needs your explicit approval; not started)

1. G1 only, as a separate research build (new directory, new bitstream, never replacing V3).
2. Gate on: C-simulation bit-exact on all golden vectors; csynth latency; post-route WNS ≥ 0;
   then board validation against the V3 reference (95,404 windows), then timing runs.
3. Expected result: the core at about 13.9 ms.
4. Cost: one HLS + Vivado run (hours) plus validation.

G2 only after G1, and only if a larger margin is required.
