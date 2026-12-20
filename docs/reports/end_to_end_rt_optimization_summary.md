# End-to-end real-time optimization: summary

2026-12-20 · V3 (raw input, on-chip normalization, INT10 Transformer, vote k = 5) on the MYIR
Z-Turn XC7Z020 · PC ↔ board over 100 Mb/s Ethernet · full report:
[end_to_end_rt_optimization.md](end_to_end_rt_optimization.md)

## Result

| Configuration (contract D: window ready → result at the PC; deadline 20.48 ms) | Timed windows | Median | p99 | Max | Misses | Bit-exact |
|---|---|---|---|---|---|---|
| Audit baseline as reported (Python client, GIL-inflated) | 30,000 | 20.58 | 37.94 | 71.72 | 29,866 (99.6 %) | yes |
| Audit baseline, same-clock lower bound (real) | 30,000 | 18.96 | 36.93 | 65.32 | ≥ 4,533 (≥ 15.1 %) | yes |
| Reproduced today, original client | 3,000 | 20.58 | 37.82 | 41.14 | 2,998 | yes |
| Reproduced today, original client + GIL fix | 3,000 | 19.94 | 45.93 | 84.39 | 980 | yes |
| Native client, complete window | 3,000 | 19.27 | 37.09 | 39.14 | 189 (6.3 %) | yes |
| + board `SO_BUSY_POLL` + PC 1-byte nudge | 3,000 | 19.20 | 19.79 | 21.78 | 11 (0.37 %) | yes |
| + all board options, complete window | 10,000 | 18.93 | 19.66 | 35.76 | 39 (0.39 %) | yes |
| **Streaming during acquisition (64-sample chunks), final, independent run** | **100,000** | **16.37** | **17.01** | **30.69** | **47 (0.047 %)** | **yes** |
| Same configuration, V4 bitstream and reference | 10,000 | 16.20 | 16.81 | 37.85 | 10 (0.10 %) | yes |

Every run delivered all windows in order at 48.828 results/s (the acquisition rate), with no
backlog.

## Answers in brief

- **Dominant bottleneck.**
  - The audit's 99.6 % was mainly the Python client's GIL: results were stamped up to one
    period late.
  - The real causes, in order:
    1. the PC held back the tail of each 32 KiB frame until the next frame (≈ 3 % of
       windows, one full period each);
    2. the 2.6 ms post-window transfer at 100 Mb/s;
    3. a rare, environment-dependent board → PC delay of up to ~15 ms that we could not
       remove.
- **Largest improvement.** Streaming each window in 64-sample chunks while it is being
  acquired: median −2.6 ms, misses 0.39 % → 0.047 %. The PC nudge removed the frame stalls.
- **Zero misses over 100,000 windows: not achieved.**
  - 47 misses: 41 on the result path / PC receive, 6 from board Python stalls, 0 from PC
    timing.
  - 95 % upper bound on the per-window miss probability: 6.6·10⁻⁴.
- **Bit-exact:** all 100,200 (V3) and 10,200 (V4) classes, logits and votes.
- **GUI** (separate process, latest-result):
  - window ready → render submitted: median 17.5 ms, 0.37 % over 20.48 ms, 1 result skipped
    (counted);
  - pixels not measured (144 Hz display: about 7–14 ms more, estimate).
- **Hard real time end to end: no.**
  - Windows, TCP over this NIC/driver pair, Linux 4.14 and CPython have no derivable worst
    case.
  - Only the FPGA core is analytically bounded (15.02–15.04 ms).
- **FPGA optimization:** not needed for this deadline. The remaining misses come from system
  stalls, not the core. Analysis only; ≈ 12–13 ms looks plausible but is not synthesized.
- **Not adopted:**
  - packed 24-bit (lossless, but slower on the ARM);
  - `TCP_QUICKACK`;
  - board-side nudge;
  - idle polling;
  - Gigabit (the PC/cable negotiated only 100 Mb/s; flapped at 1 Gb/s in 2026-11).

## Recommended claim

> On the physical system, the FPGA Transformer classifies every 20.48 ms window with a
> deterministic 15.0 ms core latency and bit-exact outputs. On the board the decision path met
> the deadline in every one of 100,000 timed windows (earlier audit). Including the PC, the
> network and the PC software, the optimized pipeline met the 20.48 ms deadline in 99.953 % of
> 100,000 windows (median 16.4 ms, p99 17.0 ms), sustaining the acquisition rate with no loss.
> It is soft real time end to end. A formal end-to-end guarantee needs the decision and the
> alarm in the FPGA logic (sensor → PL → alarm), with the PC as a non-critical display.

## Hardware worth changing

- In order of value:
  1. a sensor/ADC into the PL plus a PL alarm output (enables a formal bound);
  2. a known-good Cat5e/6 cable for Gigabit (small gain once streaming is used);
  3. a dedicated, quiet PC/NIC for demonstrations.
- No FPGA rebuild is required for the current deadline.
