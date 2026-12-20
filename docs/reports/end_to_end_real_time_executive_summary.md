# End-to-end real-time study: executive summary

2026-12-20 · branch `research/end-to-end-real-time` (local) · full report:
[end_to_end_real_time_audit.md](end_to_end_real_time_audit.md)

## Question

Can the system guarantee hard real-time behaviour end to end?

The requirement is that, for every 20.48 ms window (1,024 samples at 50 kHz), the result is
available before the next window is ready.

## Answer

**No, not for the complete system, and no defensible end-to-end guarantee exists for any
architecture that includes the PC.**

What can be defended:

| Boundary | Classification | Key number |
|---|---|---|
| FPGA inference core | **Analytically bounded** (HLS schedule, 100 MHz, timing met) | V3 15.02–15.04 ms; V4 14.86–14.88 ms |
| Board: window in RAM → class + vote (SCHED_FIFO, CPU 1) | **Empirically validated deadline compliance**: no proof, no miss observed | V3: 0 / 100,000, max 16.94 ms, bit-exact outputs (new, bitstream hash recorded); historical V3-type runs 0 / 1.4 M, max 19.25 ms. V4: 0 / 30,000, max 16.76 ms (new) |
| Board without real-time scheduling | **Demonstrated violations** | 73 / 30,000 |
| PC → board → PC (current demo, Architecture A) | **Demonstrated violations** + **communication failure under load** | 29,866 / 30,000 late; median 20.58, max 71.7 ms; Ethernet link down at maximum rate |
| → GUI update | **Demonstrated violations** | 30–48% late (2026-10-24); 42% host-only today |
| → visible pixels | **Insufficient evidence** | not measurable without an optical sensor |
| Complete system | **Not hard real-time** | — |

## Why the PC path cannot meet the deadline

- The fastest possible round trip is about 19.6 ms. That is 2.7 ms to send 32 KiB over
  100 Mb/s, about 16 ms of board processing, and the TCP stacks. This leaves no margin
  against 20.48 ms.
- Windows, TCP, CPython and Tk add unbounded tails of tens to hundreds of milliseconds.
- Even with a simulated board, the PC side alone misses the deadline.

## Why even the board result is not a proof

- **It rests on observation, not proof.** Linux 4.14 (not PREEMPT_RT), CPython, a busy-poll
  DMA wait and unlocked memory have no derivable worst case.
- **The observed maximum still rises with run length:** 16.6 → 17.6 → 19.3 ms at
  100 k → 300 k → 1.4 M windows.
- **The zero-miss probability bound is weak.** The 95% upper bound on the per-window miss
  probability is about 1.4·10⁻⁵ for 1.4 M windows after correcting for dependence. A
  probability bound is not a guarantee.

## Claims

- **Supervisor/presentation:** "The FPGA inference has a deterministic latency of 15.0 ms.
  The on-board decision path met the 20.48 ms window deadline in all 100,000 windows of a
  run with a recorded bitstream hash, with bit-exact outputs. It also met it in 1.73 million
  earlier windows of the same design (max 19.25 ms). This is empirical, not formally
  proven. The
  PC display path is soft real-time: it keeps up on average but misses the per-window
  deadline."
- **Paper:** the same claim, plus the explicit boundary taxonomy, the coordinated-omission-free
  measurement method, and the statistical bounds with their caveats. Do not use "hard
  real-time" without qualification.

## Recommended path

1. **Now (no hardware change):** reframe the demo as Architecture B. The decision is made on
   the board, and the display is best-effort with an age indicator. Present the board
   boundary as the real-time contract.
2. **Next board session:**
   - restore the Ethernet link (operator replug or power cycle);
   - run the scripted GUI, PC-load, recovery, `TCP_QUICKACK` and `mlockall`+GC-off
     experiments, plus a V4 endurance run of at least 300 k windows.
3. **For a formal guarantee:**
   - Architecture C: sensor/ADC → PL → hardware alarm;
   - add a PL cycle counter and a PL watchdog.

## Constraints respected

- Nothing on the board was flashed, installed or reconfigured.
- No baseline artifact was changed.
- Nothing was merged or pushed.
