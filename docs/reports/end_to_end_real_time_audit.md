# End-to-end real-time audit of the FPGA Transformer fault-diagnosis system

**Date:** 2026-12-20 · **Branch:** `research/end-to-end-real-time` (local only, created from
`main` f9720eb; not pushed)

**Tools:**
- `tools/end_to_end_rt/`; board-side scripts in `tools/end_to_end_rt/board/`
- tests: `tests/end_to_end_rt/` (13 pass)

**Evidence:**
- `artifacts/experiments/end_to_end_rt/` (audit, physical, host_only, figures)
- `evidence_manifest.json` with SHA-256

Every number below is labelled as one of:

| Label | Meaning |
|---|---|
| **MEASURED-PHYSICAL** | measured on the board / PC |
| **RE-DERIVED** | recomputed from historical raw timestamps |
| **ANALYTIC** | derived from HLS schedules or arithmetic under stated assumptions |
| **HOST-ONLY** | PC only, no board |
| **SIMULATED** | model, never hardware evidence |

The validated baseline (weights, constants, golden vectors, bitstreams, deployed driver,
presentation) was not modified. On the board, only existing deployments were used. Nothing
was flashed, installed or reconfigured: no kernel, boot file, network or permanent setting
was changed. The board was powered and reachable over SSH until the Ethernet failure of
§8.4 (MYIR Z-Turn XC7Z020, Linux
4.14.0-xilinx `SMP PREEMPT`, PYNQ 2.4 / Python 3.6).

---

## 0. Bottom line

1. **The complete system is not end-to-end hard real-time, and no defensible end-to-end
   guarantee can be established for any architecture that includes the PC.**
   - Under the project's own end-to-end deadline (release → result or GUI ≤ 20.48 ms), the
     PC → board → PC path fails by construction. A 32 KiB window needs about 2.7 ms on the
     100 Mb/s link, and the board stage needs about 16.1 ms.
   - The Windows / TCP / Python / Tk stages have no bounded worst case. Measured tails reach
     tens to hundreds of milliseconds (§8).
2. **The board boundary is the strongest result: "window available in board RAM → class
   and vote available on the board".** It is **empirically validated deadline compliance**.
   - Re-derived from raw timestamps: 0 misses in 1.4 M windows in the historical runs.
   - New in this study, with recorded V3 bitstream identity: 0 misses in 100,000 windows,
     max 16.94 ms, with the vote readout inside the timed interval.
   - It is **not** an analytical guarantee. The ARM software (Linux 4.14 without PREEMPT_RT,
     CPython, busy-poll DMA wait, no memory locking) has no derivable worst-case execution
     time.
   - The observed maximum keeps growing with run length (16.56 → 17.58 → 19.25 ms at
     100 k → 300 k → 1.4 M windows).
3. **Only the FPGA computation has a deterministic analytical bound:** V3 HLS latency
   1,502,103–1,504,183 cycles, i.e. 15.02–15.04 ms at 100 MHz, with post-route timing met.
4. **A formal end-to-end guarantee requires moving the decision path off the PC and
   eventually out of Linux user space:**
   - Architecture B: on-board decision plus asynchronous display.
   - Architecture C: sensor → FPGA → hardware alarm.
5. **New physical evidence for Architecture A (PC → board → PC), V3, 30,000 periodic
   windows:**
   - Every result arrived and was correct, and throughput matched the input rate
     (48.83 / s).
   - **99.6% of the results missed D = 20.48 ms.** The median was 20.58 ms and the maximum
     71.7 ms.
   - Under sustained maximum-rate traffic, the board's Ethernet link failed and did not
     recover (§8.4). The remaining physical experiments could not run; they are scripted
     for the next board session.
   - V4 board-boundary timing was measured for the first time: 0 / 30,000 misses, max
     16.76 ms, outputs bit-exact.

## 1. Scope and method

1. **Code reconstruction.** The pipeline was reconstructed from source for every version
   (§3).
2. **Re-derivation of existing evidence.** Every historical real-time number was recomputed
   from the raw per-window timestamps (`python -m tools.end_to_end_rt.audit_existing`), and
   each run's boundary, scheduling, input and pacing were identified (§2).
3. **Contracts.** Timing contracts A–H were defined with start events, end events and
   deadlines (§4).
4. **Boundedness.** Each stage was examined for a defensible upper bound (§5).
5. **New physical experiments.** New, non-destructive physical experiments were run with
   new instrumentation (§6–§8):
   - the board boundary with recorded bitstream identity and the vote readout timed;
   - a new **PC → board → PC** path measured on one clock;
   - maximum rate, GUI, PC load, recovery after injected stalls, and a TCP improvement.
6. **Interpretation.** Statistics are interpreted with their limits (§9), improvements and
   architectures are evaluated (§10–§11), and every boundary is classified (§12).

## 2. Audit of the existing real-time evidence (RE-DERIVED)

`artifacts/experiments/end_to_end_rt/audit/audit_existing.json`. All 18 board-side runs, the
throughput loop and the two end-to-end GUI runs were recomputed from raw files. **Every
reported number reproduced exactly.** Miss counts are identical, maxima agree within 0.01 ms,
and the independent end-to-end verifier `tools.verify_e2e_20261024` returns rc 0 with the
same tails.

### 2.1 Requirement

- f_s = 50 kHz and a window of 1,024 samples with stride 1,024, so the window period is
  P = **20.48 ms** and the required throughput is **48.828 windows/s** (`src/config.py`).
- The signed proposal asks for "real-time monitoring" and for latency and throughput to be
  *evaluated*. **It states no numeric latency deadline**
  (`docs/project_definition/extracted/…Proposal_v5_Final_Signed.md`, lines 46, 107, 178).
- The deadlines used so far, P for the board stage and for the end-to-end path, were
  project-defined criteria frozen before measurement
  (`hard_rt_acceptance_criterion_20261024.md`, `e2e_hard_rt_criterion_20261024.md`). This
  audit keeps them and does not relax them.

### 2.2 What each historical experiment measured

**Board-side RAM-preloaded runs.**
- Runs: R0–R2, L1, K1–K3, the raw-core runs and S01 (`tools/board/fpga_rt_acceptance.py`).
- Measured: response time against a fixed absolute release schedule.
- Boundary: release k = t0 + k·20.48 ms on the board's `perf_counter` (CLOCK_MONOTONIC) →
  copy from the RAM buffer into the DMA buffer → MM2S → FPGA (Python busy-poll on the DMA
  idle bit) → S2MM → `pred_class` register read.
- Inputs: preloaded 4,096 test windows, cycled.
- Handling: late windows are processed, never skipped; none are dropped.
- **Not included:** acquisition, any PC, network, display, or the vote-register read.
- Scheduling: SCHED_FIFO 50 on CPU 1 per process, except R0.

| Run | Bitstream / version | Identity evidence | Accepted | Misses | p99.9 | p99.99 | **Max (ms)** |
|---|---|---|---|---|---|---|---|
| R0 (SCHED_OTHER) | V1 + argmax | report text (BIT ce3c254b) | 30,000 | **73** | 24.18 | 36.35 | **43.86** |
| R1 | V1 + argmax | report text | 30,000 | 0 | 16.40 | 16.47 | 16.55 |
| R2 | V1 + argmax | report text | 30,000 | 0 | 16.41 | 16.48 | 16.51 |
| L1 | V1 + argmax | report text | 100,000 | 0 | 16.40 | 16.49 | 16.56 |
| K1 / K2 / K3 (PREEMPT_RT) | V1 + argmax | report text | 30 k / 30 k / 100 k | 0 | 16.35–16.36 | 16.41–16.42 | 16.45–16.47 |
| raw core 2026-11-09 | **V2 (asserted)** | **none recorded** | 30,000 | 0 | 16.56 | 16.62 | 16.64 |
| vote 30 k 2026-11-11 | **V3 (asserted)** | **none recorded** | 30,000 | 0 | 16.55 | 16.61 | 16.66 |
| endurance-1 | **V3 (asserted)** | **none recorded** | 300,000 | 0 | 16.55 | 16.69 | 17.58 |
| **endurance-2** | **V3 (asserted)** | **none recorded** | **1,400,000** | **0** | 16.55 | 16.63 | **19.25** |
| S01 (7 interference conditions) | V3 (by deployment name in the runner) | name only | 7 × 30,000 | 0 | — | — | 16.61–16.91 |
| **V4** | noise-augmented weights | — | **no deadline run existed** | — | — | — | — |

**Audit findings.**
1. **Identity gap for V2/V3.** The 1.4 M endurance run has no `run_meta.json` and no
   bitstream hash. Its `reference_check.json` compares logits with the **raw-argmax**
   C-model. The vote overlay does not change logits, so this evidence **cannot distinguish
   V2 from V3**; "V3" rests on text notes. The board run directory
   (`/home/xilinx/raw_core_rt_20261111_173322`) still exists but holds no command line with
   the bitstream path. This study closes the gap with a new identity-proven V3 run (§8.1).
2. **The vote readout was never timed.** In V3, voting runs inside the same HLS call before
   the function returns (`transformer_top_seq256_raw1024_dsp_margin_vote.cpp:564-583`), so
   its *compute* lies within the measured FPGA time. The AXI-Lite readout of
   `vote_class`/`vote_count` was outside the timed loop.
3. **The observed maximum grows with run length** (100 k → 16.56 ms, 300 k → 17.58 ms,
   1.4 M → 19.25 ms) while p99.9 stays at about 16.55 ms. The tail is a rare-event tail, not
   a bound. In the two worst 1.4 M windows (19.25 and 19.05 ms), the "S2MM wait + class read"
   stage took 18.32 and 18.11 ms against a median of 15.13 ms. The HLS core has a fixed
   latency, so the extra ~3 ms came from software observing completion or from memory/AXI
   contention; software timestamps cannot separate the two.
4. **Clocks.** The board's wall clock is wrong (guard logs show 2019). All board timing uses
   `perf_counter` (CLOCK_MONOTONIC) intervals, which are unaffected.

**Throughput loop (2026-10-22).**
- What it is: `fpga_live_runner.py`, prepared INT10 codes gzip-read from the SD card,
  **paced by the core itself (no release schedule)**.
- Throughput: 60.94 windows/s (pipelined) and 53.83 (serial), both above 48.83.
- The "**723**" figure is **iterations longer than 20.48 ms (service time), not deadline
  misses**: 96 of them were over 100 ms, max 847.9 ms, mostly SD/gzip read stalls. Raw
  `timing.npz` reproduces 723 exactly; the serial loop had 1,144.
- Average throughput above the requirement does not imply per-window compliance.

**End-to-end GUI runs (2026-10-24).**
- Path: release → Tk render, via a TCP publisher and the Windows Tk GUI, with clock sync.
- Late windows: 14,489 / 30,000 and 8,866 / 30,000. Max 112.1 / 135.1 ms. Clock-error bound
  1.31 / 0.37 ms.
- The existing SSH/RAM demo mode had 30,000 / 30,000 late (max 291.7 ms, driven by an 80 ms
  GUI poll).
- Verdict then: "END-TO-END HARD REAL-TIME NOT VERIFIED". **Confirmed.**

**PREEMPT_RT (2026-10-24, authorised then).** A PREEMPT_RT kernel was booted once and
compared. It made no practical difference: tails 0.03–0.10 ms lower, with more involuntary
context switches. The board was restored to the stock kernel. **Not repeated here.**

## 3. The actual pipeline per version (from source)

`artifacts/experiments/end_to_end_rt/figures/fig00_architecture_timing_boundaries.png`,
`fig00b_versions.png`

| Version | Data source | Board input | FPGA | Result path to PC | Display |
|---|---|---|---|---|---|
| **V1** dma16 / argmax | MAFAULDA, z-score + INT10 on PC (offline) | INT10 codes from SD (gzip) or RAM | 4:1 aggregation, Transformer, [argmax register] | SSH stdout lines → `host/live_fpga.py` | Tk viewer (80 ms poll) |
| **V2** raw core | MAFAULDA raw 24-bit codes (emulated ADC) | raw codes, SD or RAM | z-score + INT10 + Transformer + argmax | as V1 / UART demo | as V1 |
| **V3** raw + vote | as V2 | as V2 | V2 + temporal majority vote k=5 (registers) | as V1; TCP publisher (`ram_tcp_e2e_demo`); UART | Tk (1 ms tick in TCP mode) |
| **V4** | as V3 | as V3 | **same hardware as V3**, noise-augmented weights (separate BIT, `35a989a9…`) | as V3 | as V3 |

**Mechanisms that matter for timing:**
- **DMA wait.** PYNQ 2.4 `DMAChannel.wait()` is a pure Python busy loop on the idle bit
  (`pynq/lib/dma.py:130-139`). There are no interrupts, and the CPU is occupied until the
  FPGA finishes.
- **Kernel.** 4.14 `CONFIG_PREEMPT`, HZ=100, `NO_HZ_IDLE`, high-resolution timers.
  `sched_rt_runtime_us` = 950,000 (RT throttling at 95%). CPU idle states are enabled. The
  cpufreq driver is not loaded, so the frequency is fixed (BogoMIPS 666).
- **Memory.** A 1 GiB swap file is active and the runners do not lock memory; 1,576 minor
  faults were measured in the 100 k timed loop. The DMA buffers are contiguous (xlnk).
- **IRQs.** Ethernet and SD interrupts are on CPU 0. CPU 1 receives only the local timer and
  IPIs, and runs the SCHED_FIFO 50 inference loop.
- **Network.** 100 Mb/s full duplex, already set. TCP is used; retransmission is governed by
  RTO (Linux minimum 200 ms).
- **PC.** Windows 11, CPython 3.12 (GIL), Tk event loop, DWM compositor. No real-time
  scheduling class.

**No version has a physical sensor.** "Window ready" is always an emulated event (PC replay
or RAM preload).

## 4. Timing contracts

Notation: T = 20.48 ms (period). Release r_k is when window k is complete and available
("window ready"). D is the relative deadline.

| ID | Start event | End event | Deadline used | Rationale |
|---|---|---|---|---|
| **A** FPGA computation | `ap_start` (first input beat) | `ap_done` (class + vote registers valid) | none needed (bounded < T) | pure hardware stage |
| **B** board boundary | r_k with the window in board RAM (DMA-ready) | class + vote available to board software | **D = T** (frozen 2026-10-24) | D ≤ T on a single server ⇒ no backlog can build |
| **C** PC → board → PC | r_k on the PC (window ready on PC) | result record received by the PC | **D = T** (original end-to-end criterion) | as decided 2026-10-24; not relaxed |
| **D** window ready → result available | r_k | result available where the decision is used (Arch A: PC; Arch B/C: board or PL) | D = T | the decision must exist before the next window is complete |
| **E** → GUI update | r_k | `update_idletasks()` returned after the result's widget update | D = T | frozen 2026-10-24 |
| **F** → visible pixels | r_k | photons of the updated pixels | none achievable | needs an optical sensor; adds ≥ 1 display frame (16.7 ms at 60 Hz) |
| **G** first sample → result | first sample of window k | result (as in D) | = T + D (derived) | the window takes T to acquire |
| **H** fault onset → stable vote | physical onset t_f | vote_class = fault, held | conditional (§4.2) | algorithmic delay of voting |

### 4.1 Separating the quantities

- **Acquisition duration:** a full window needs T = 20.48 ms before processing can start. It
  is part of G, not of B–E.
- **Throughput requirement:** sustain one window every T indefinitely with bounded queues.
  Sufficient condition per stage: worst-case service time C < T.
- **Pipeline latency:** in a pipelined design, latency may exceed T while throughput is still
  sustained (stages overlap).
- **No relaxation of C, D and E.** Allowing D > T would need a project-level justification,
  such as a machine-protection time constant. None exists in the proposal, so the frozen
  D = T is kept for C, D and E, and latency distributions are reported separately.
- **Queueing delay:** windows waiting behind earlier windows (board ring, TCP, PC queue).
- **Freshness / age of information:** age of the displayed result = now − r_k. It is
  reported as latency at display time; "stale" means older than 2T.
- **Release jitter:** actual send or start − intended release. It is charged to the window.

### 4.2 Contract H: fault onset to a stable voted decision (vote k = 5)

The IP votes over the newest 5 window classes (ties go to the most recent,
`host/temporal_vote.py`). If the onset t_f falls inside window j, then:
- window j is mixed;
- windows j+1, j+2, … are fully faulty, and the first is complete at r_{j+1} ≤ t_f + 2T.

**Assumption H1:** every fully faulty window is classified correctly. Under H1, the vote
turns to the fault class after at most 3 fully faulty windows (majority 3 of 5, with up to 2
older normal votes). The bound is:

  t_decision − t_f ≤ 4T + D = 81.92 ms + D.

**H1 is not guaranteed.** The classifier is wrong on some windows: validation 98–99.9%
depending on the model (SP03), 82.8% at 0 dB for the deployed model, and 16/232 transitions
unresolved at 0 dB (ledger H01).

| Claim | Status |
|---|---|
| Computational overhead of voting | microseconds of FPGA logic, plus a 0.13 ms median register read (MEASURED-PHYSICAL, §8.1) |
| Algorithmic delay of voting | at least 3 windows (≥ 61 ms), regardless of hardware |
| Bounded fault-detection delay | only as a conditional statement under H1; **not** a guarantee |

## 5. Hard-real-time feasibility per stage

| Stage | Bound available? | Basis | What prevents a guarantee |
|---|---|---|---|
| FPGA core (A) | **Yes (ANALYTIC)**: V3 15.02–15.04 ms (HLS min/max cycles); V4 14.86–14.88 ms | HLS schedule; fixed loop trip counts; raw-ingress variation of ±2,080 cycles; post-route WNS +0.135 ns at 100 MHz (V3) | assumes the input stream is fed without stalls and the clock is correct; the HLS latency excludes stream-wait time |
| MM2S / S2MM DMA (32 KiB in, 16 B out) | **Partly**: measured 0.40 ms median MM2S, max 0.86 ms (100 k); no formal bound | AXI-HP → DDR shared with the ARM | DDR/AXI arbitration with CPU traffic (S01 `mem_copy` raised p50 by 0.5 ms); no QoS configuration |
| ARM copy to DMA buffer, busy-poll, register reads | **No** | Python 3.6 interpreter on Linux 4.14 `PREEMPT` | non-preemptible kernel sections; IRQ and softirq on CPU 1 (local timer); page faults (no `mlockall`, swap active); CPython GC and allocation; RT throttling (95%) if the busy share were higher; no WCET analysis for CPython or Linux |
| Board TCP receive / send | **No** | Linux TCP | delayed ACK, slow-start after idle, RTO ≥ 200 ms on any loss |
| PC sender, receiver, Python, GIL | **No** | Windows 11, CPython | no RT class; HOST-ONLY probe: absolute-release error max 10.6 ms, p99.9 2.2 ms, even with a 1 ms timer and spin |
| Tk GUI update | **No** | event loop | timers and queue; measured tails up to 118 ms (2026-10-24) |
| Display (DWM + monitor) | **No** | compositor and scan-out | ≥ 1 frame, unmeasured |

**Response-time analysis (board boundary, under explicit assumptions).** Model one periodic
task τ on CPU 1 with T = D = 20.48 ms and C = C_copy + C_dma + C_fpga + C_read, at the
highest user priority. Its response time is R = C + I + B, where I is interference from
anything running on CPU 1 above SCHED_FIFO 50 (hard IRQs, IPIs, high-priority kernel
threads) and B is blocking (non-preemptible kernel sections, page faults, GC).

- **C_fpga** is bounded analytically: 15.04 ms max.
- The measured maxima of the other parts are about 0.7 ms (copy), 0.9 ms (MM2S) and 0.8 ms
  (register reads). **These are observations, not bounds.**
- **I and B are not bounded** on this software stack. Linux 4.14 `PREEMPT` documents no
  maximum non-preemptible section, and CPython has no WCET model.

Hence R cannot be bounded analytically. A sufficient condition is
I + B < T − ΣC_max ≈ 20.48 − (15.04 + 2.4) ≈ 3.0 ms. Every run satisfied it (largest observed
excess about 3.2 ms in the 1.4 M run, still within the 4.4 ms slack). It is *observed*, not
proven. PREEMPT_RT bounds kernel latency much better in practice, but on this board it did not
change the outcome (§2.2). Neither PREEMPT_RT nor SCHED_FIFO alone yields a guarantee:
- they do not remove CPython;
- they do not remove the busy-poll design;
- they do not remove DDR contention;
- they do not remove the unanalysed driver paths.

## 6. Instrumentation (new)

| Component | Role |
|---|---|
| `board/rt_stage_runner.py` | Same timed loop as the validated runner. Adds bitstream SHA-256 on the board, the vote-register read inside the loop, timestamps for release / start / copy_done / send_done / done / class_done / vote_done, minor and major faults, optional `mlockall` and GC-off (off by default) |
| `board/e2e_rt_server.py` | Receiver process (CPU 0, FIFO 40) → 4-slot shared-memory ring → inference process (CPU 1, FIFO 50; validated placement). Bounded: a full ring stops reading, so TCP backpressure reaches the PC, which records the lateness; nothing is dropped. Result record has 8 board timestamps. Optional `TCP_QUICKACK` |
| `pc_client.py` | Fixed absolute releases on the PC clock (prevents coordinated omission); one result per window; optional Tk rendering (stamp after `update_idletasks`); PC load; injected stall. Verifies every class and logit against the C-model and every vote against the Python vote reference |
| `run_board.py` | Preflight (board idle, temperature < 65 °C, bitstream and HWH hashes), new board directory, existing temperature guard (75 °C), fetch, `run_meta.json` |
| `analysis.py` | Percentiles only where the sample supports them (p99.9 needs ≥ 1,000; p99.99 ≥ 10,000); misses, lateness, max consecutive misses; missing / duplicate / out-of-order; queue occupancy; throughput; one-sided zero-miss bound with AR(1) dependence correction. `verdict` refuses "compliance" for any run with drops, gaps, wrong outputs or an abort |
| `sim_server.py`, `simulate.py` | SIMULATED counterparts for tests |
| `audit_existing.py`, `collect.py`, `diagram.py`, `manifest.py`, `pc_timer_probe.py` | re-audit, consolidation and figures, diagrams, evidence manifest, host-only PC probe |

**Cross-clock rule.** No timestamp from one machine is subtracted from one taken on the other.
- C, D and E are single-clock (PC) intervals from the PC's own release.
- Board stages are single-clock (board) intervals.
- "Network and stacks" is (PC send start → PC receive) − (board first byte → board send). Each
  term is a same-clock interval; drift over 20 ms is below 1 µs.

**Instrumentation overhead.**
- PC: `perf_counter` costs 203 ns (HOST-ONLY).
- Board: the 7 timestamps add about 7 × 1–2 µs. Board-side overhead is otherwise
  indistinguishable from the validated runner (V3 p50 16.10 vs 15.97 ms; the difference is
  the added vote read, 0.13 ms).

## 7. Experiments run

The board was physically available and idle. All runs used existing deployments, with the
temperature guard active (start ≤ 59 °C, max ≤ 63 °C).

| # | Experiment | Deployment / BIT | Windows | Purpose |
|---|---|---|---|---|
| 1 | B, V3, identity-proven | vote `d721ebf8…` | 100,200 | close the V3 identity gap; time the vote readout; long-duration |
| 2 | B, V4 | vote-noiseaug `35a989a9…` | 30,200 | first V4 timing evidence |
| 3 | C/D periodic | V3 | 30,200 | PC → board → PC against fixed releases |
| 4 | C/D max rate (2 in flight) | V3 | 10,200 | sustained throughput: **FAILED, board Ethernet link down (§8.4)** |
| 5 | E with GUI | V3 | 10,200 | **not run (outage)**; PC side measured host-only (§8.6) |
| 6 | C/D with PC load (2 busy processes) | V3 | 10,200 | **not run (outage)**; host-only (§8.6) |
| 7 | C/D recovery | V3 | 10,200 | **not run (outage)**; host-only (§8.6) |
| 8 | C/D with `TCP_QUICKACK` | V3 | 10,200 | **not run (outage)** |
| 9 | B, V3, `mlockall` + GC off | V3 | 30,200 | **not run (outage)** |
| s | smoke | V3 | 600 | path validation |

Cold start is reported for every run (first window and warm-up maximum). Earlier board
interference (S01), the PREEMPT_RT comparison, and the GUI and TCP-publisher experiments were
not repeated; their raw data were re-derived (§2).

## 8. Results (MEASURED-PHYSICAL unless labelled)

Consolidated in `artifacts/experiments/end_to_end_rt/physical_summary.json` (re-derived from raw
timestamps by `collect.py`).

### 8.1 Board boundary B: V3 identity-proven (MEASURED-PHYSICAL, new)

Run `physical/20261220_122700_v3_stage100k/`.
- Bitstream SHA-256 `d721ebf8…` (vote overlay), computed by the runner on the board and
  equal to `run_meta`.
- SCHED_FIFO 50 on CPU 1, `vote_k` = 5.
- Boundary: release → **vote-register read** (vote readout now inside the timed interval).

**Result: 100,000 accepted windows, 0 misses.**

| Response (ms) | Value |
|---|---|
| min | 16.07 |
| median | 16.10 |
| p99 | 16.62 |
| p99.9 | 16.78 |
| p99.99 | 16.89 |
| **max** | **16.94** |
| margin to 20.48 ms | 3.54 ms |

- **Cold start:** first window 16.31 ms; warm-up maximum 16.70 ms.
- **Integrity:** all 100,200 classes and logits equal the C-model; all 100,200 votes equal
  the Python vote reference; 0 aborts.
- **System counters:** 1 involuntary context switch, 0 major faults, **1,576 minor faults**
  inside the timed loop (memory not locked).
- **Temperature:** 57.8 → 58.9 °C.

**Stages** (median / p99.9 / max, ms):

| Stage | Median | p99.9 | Max |
|---|---|---|---|
| start lag | 0.005 | 0.020 | 0.098 |
| copy | 0.434 | 0.628 | 0.694 |
| MM2S | 0.402 | 0.771 | 0.863 |
| **FPGA + S2MM** | **14.961** | **15.020** | **15.080** |
| class read | 0.169 | 0.380 | 0.454 |
| vote read | 0.127 | 0.275 | 0.376 |

The FPGA stage is nearly constant (spread 0.12 ms), consistent with the HLS bound. Variation
comes from the software stages.

**Zero-miss 95% upper bound per window:** 3.0·10⁻⁵ treating windows as independent;
**2.1·10⁻⁴** after the dependence correction (ρ = 0.75, n_eff ≈ 14,600).

### 8.2 Board boundary B: V4 (MEASURED-PHYSICAL, first V4 timing evidence)

Run `physical/20261220_130305_v4_stage30k/`, BIT `35a989a9…`.

- **30,000 windows, 0 misses.** Median 16.10, p99.9 16.60, **max 16.76 ms**.
- 2 involuntary context switches, 228 minor faults, 0 major faults.
- **Integrity** (checked offline with `check_outputs.py` → `output_check.json`): all 30,200
  classes and logits equal the V4 C-model (`noiseaug_int10_20261111/csim_raw_argmax`), and all
  30,200 votes equal the Python vote reference. The same tool confirms the V3 100 k run
  (100,200 / 100,200).

### 8.3 PC → board → PC, contracts C/D (MEASURED-PHYSICAL, new)

Run `physical/20261220_131432_rt_periodic30k/`: V3, fixed absolute releases on the PC every
20.48 ms, 30,000 accepted windows, GUI disabled.

**Integrity:**
- 30,200 / 30,200 received; 0 missing, duplicate or out-of-order windows.
- All classes, logits and votes equal the references.
- Sustained throughput **48.828 results/s**, exactly the release rate, so no backlog builds.
- Maximum PC-side queue: 4 windows. Maximum board ring: 3.

**Latency (window ready → result received at the PC; ms):**

| min | median | p95 | p99 | p99.9 | p99.99 | **max** |
|---|---|---|---|---|---|---|
| 19.64 | 20.58 | 33.62 | 37.94 | 43.54 | 63.28 | **71.72** |

**Deadline 20.48 ms: 29,866 / 30,000 late (99.6%)**, max lateness 51.2 ms, 3,889 consecutive
misses. The run is integrity-valid, so this is a **demonstrated violation**, not a
measurement artefact.

**Why** (stage medians / p99.9, ms):

| Stage | Median | p99.9 |
|---|---|---|
| PC release lateness | 0.007 | 7.95 (max 46.2) |
| PC send call | 0.11 | 1.25 |
| **board frame receive** | **2.66** | **20.73** (32 KiB at 100 Mb/s ≈ 2.65 ms on the wire) |
| board queue wait | 0.08 | 14.56 |
| board copy + MM2S | 0.91 | 2.44 |
| FPGA + S2MM | 14.95 | 15.01 |
| class + vote read | 0.30 | 0.63 |
| **network + both TCP stacks** (rest) | **1.61** | **11.56** (max 25.7) |

- The **minimum** round trip (19.64 ms) is already within 0.84 ms of the deadline: wire
  time + board stage + stacks. The path cannot meet D = T with margin **by construction**.
- The tail comes from occasional slow frame receptions (up to about 20–33 ms), which then
  queue the next window behind the busy FPGA. This is consistent with TCP flow-control and
  delayed-ACK interaction; a `TCP_QUICKACK` test was prepared but could not run (§8.5).
- **Contract G** (first sample → result) = 20.48 ms + D, i.e. 40.12 ms minimum and 92.2 ms
  maximum observed in this run.

### 8.4 Sustained maximum rate: communication failure (MEASURED-PHYSICAL, new)

Run `physical/20261220_132527_rt_maxrate10k_FAILED/`: V3, back-to-back 32 KiB windows, at
most 2 in flight.

- About 96 s after the overlay load, the Zynq GEM driver logged
  `macb … eth0: wait for end of transfer timed out`. Seventy-one seconds later it logged
  `link down`.
- The board kept running: the serial console was alive, load ≈ 0, no research process was
  left. But **eth0 stayed NO-CARRIER with no automatic recovery**.
- The PC TCP stack aborted the connection (WinError 10053).
- **No timing data from this run are reported.**

This is a **demonstrated failure of the communication path under sustained load**, an
availability failure and not only a latency tail. Together with the 2026-10 note that the
1 Gb/s link dropped under load, it shows that the Ethernet path cannot be part of a
hard-real-time critical path without a robustness redesign.

The client then hung, because the receiver thread died without signalling. That bug was fixed
(`pc_client.py`): errors are recorded and the run ends ABORTED, which `verdict` classifies as
invalid. A regression test was added. Diagnostics were read-only over the serial console
(`serial_console_diagnostics.txt`).

### 8.5 Experiments blocked by the outage

The following were prepared and scripted, and **not run**, because the board's network was
down and restoring it needs an operator action (cable replug or power cycle) or a privileged
`ip link` change that was not authorised:
- GUI on, physical (E);
- PC load, physical;
- recovery after injected board and PC stalls, physical;
- `TCP_QUICKACK`;
- V3 with `mlockall` + GC off.

Commands are in §14 and in `artifacts/experiments/end_to_end_rt/e2e_rt_campaign.sh`.

### 8.6 PC side with a simulated board (HOST-ONLY PC + SIMULATED board)

`host_only/host_experiments.json`. The board is replaced by `sim_server` on localhost
(16.1 ms service, the measured V3 median). The PC sender, TCP stack, Python receiver and Tk
GUI are real. 2,900 windows each:

| Case | D median | D p99.9 | D max | Misses (D = 20.48) | Notes |
|---|---|---|---|---|---|
| baseline | 16.76 | 28.73 | 34.19 | 37 | PC release lateness max 12.9 ms; loopback stack up to 11 ms |
| **GUI on** | 17.10 | 41.14 | 46.19 | 353 | **E (→ GUI update) median 18.79, p99.9 60.04, max 66.72 ms; 1,215 / 2,900 late (42%)**; GUI update itself median 1.64, max 44.75 ms |
| 2 busy processes | 16.66 | 18.89 | 21.39 | 2 | fewer misses than baseline. A plausible but **unverified** explanation is fewer CPU idle-state exits; **not** an improvement to rely on |
| recovery (200 ms board stall at 1,000; 200 ms PC stall at 2,000) | 16.67 | 217.07 | 241.02 | 101 (max 50 consecutive) | queue peaked at 12, then drained; nothing lost |

Even with a perfect simulated board, **the Windows/Python PC side alone misses the
deadline**, and enabling the GUI makes it much worse.

**Coordinated omission (SIMULATED, `simulate.py`):**
- With 16 ms service, one 200 ms stall causes **44 real deadline misses**.
- A naive "sleep T after each result" loop would report **1**.
- Recovery takes ⌈backlog / (T − C)⌉ = 44 windows, exactly as predicted.
- This is why every new experiment uses fixed absolute releases.

### 8.7 Figures

In `artifacts/experiments/end_to_end_rt/figures/`:

| File | Content |
|---|---|
| `fig00` | architecture, clocks, queues, contracts A–H |
| `fig00b` | versions |
| `fig01` | tail CCDF of all boundaries |
| `fig02` | histograms |
| `fig03` | timelines, with PC queue occupancy |
| `fig04` | C/D stage breakdown |
| `fig05` | release jitter: board timed loop vs PC sender |

## 9. Statistics: what zero misses does and does not mean

For N accepted windows with zero misses, the one-sided 95% upper bound on the per-window miss
probability (exact binomial) is p ≤ 1 − 0.05^(1/N) ≈ 3/N:

| Run | N | Upper bound (independent windows) | Upper bound (AR(1)-corrected) |
|---|---|---|---|
| V3 1.4 M | 1.4 M | 2.1·10⁻⁶ | ≈ 1.4·10⁻⁵ |
| V3 100 k (new) | 100 k | 3.0·10⁻⁵ | ≈ 2.1·10⁻⁴ |

Caveats:
- **Windows are not independent.** The lag-1 autocorrelation of latency is 0.67–0.75 in every
  run. The AR(1) correction (n_eff = n(1−ρ)/(1+ρ)) is a heuristic, not exact.
- **Rare events have common causes.** A system event (I/O burst, memory scan, thermal or
  clock effect) affects many windows at once. The binomial model does not describe them.
- **The bound covers only the conditions tested:** this board, this load, this temperature
  range, this kernel and these durations.
- **It is not a worst-case bound.** A probability bound is never a guarantee that no miss
  occurs. **None of these numbers is a proof of hard real-time behaviour.**

## 10. Improvements investigated

| Improvement | Status | Effect |
|---|---|---|
| SCHED_FIFO 50 + CPU affinity (board) | existing, validated | 73 → 0 misses in 30 k (R0 vs R1) |
| PREEMPT_RT kernel | existing study (2026-10-24) | no practical change; not repeated, not recommended before the presentation |
| `mlockall` + GC disabled in the timed loop | **implemented (runner option), not run** (outage) | expected to remove the 1,576 minor faults per 100 k; unmeasured |
| `TCP_QUICKACK` on the board receiver | **implemented (server option), not run** (outage) | targets the slow frame receives of §8.3; unmeasured |
| Client that ends as ABORTED on connection loss | **implemented + regression test** | prevents a hung or silently partial run from counting as a pass |
| Bounded 4-slot ring with backpressure (no drops) | new (server) | queue occupancy is measured and bounded; nothing dropped |
| Decision off the critical display path (Architecture B) | design | display becomes non-critical; the board boundary becomes the contract |
| FPGA cycle counter (release, start, done timestamps in PL) | proposed | would separate FPGA time from software observation delay (the 18.3 ms outliers) |
| Interrupt-driven DMA instead of busy-poll | proposed | needs a driver change (not exposed in PYNQ 2.4) |
| PL watchdog on a missing result within T | proposed | bounded failure detection |
| Hardware alarm output (GPIO/LED from the vote register in PL) | proposed | removes software from the alarm path |
| Direct sensor (ADC) → PL streaming | proposed (Architecture C) | removes PC, network and ARM from the critical path |

## 11. Architectures

| | **A: PC → FPGA → PC → GUI (current demo)** | **B: decision on the board, PC display asynchronous** | **C: sensor → FPGA → hardware alarm** |
|---|---|---|---|
| Feasibility | exists; fails D = T by construction (§8) | needs only a reframing plus small software changes; the board stage already exists | needs ADC/sensor hardware and a PL acquisition front end |
| Changes needed | none | treat the board result as the decision; PC display becomes best-effort with an age-of-information indicator; board-side deadline monitor and logging | ADC interface (SPI/I²S) into PL; window assembly in PL; GPIO alarm from `vote_class`; PL watchdog; cycle-counter timestamps |
| Effort | 0 | days | weeks to months |
| Components with defensible bounds | FPGA core only | FPGA core (analytic); board boundary (empirical) | acquisition (deterministic sample clock), window assembly, FPGA core, vote, GPIO: all cycle-countable |
| Remaining uncertainty | network, Windows, Python, Tk, display | ARM software (CPython/Linux), DDR contention | sensor/ADC behaviour, the PL clock, single-event upsets; the classifier's correctness (H1) is a separate, non-timing question |
| Hardware needed | — | — | accelerometer + ADC (e.g. Pmod-class SPI ADC), wiring to the Z-Turn headers |
| Strongest supportable claim | "average throughput sufficient; end-to-end latency soft real-time" | "**empirically validated** board-side deadline compliance; display non-critical" | "**analytically bounded** sample-to-alarm latency under stated hardware assumptions (hard real time in the formal sense)" |

## 12. Classification of every boundary

| Boundary | Strongest justified classification | Evidence |
|---|---|---|
| A: FPGA computation | **Analytically bounded** under explicit assumptions (100 MHz clock, timing closure, unstalled input stream): 15.02–15.04 ms (V3) | HLS csynth reports; post-route WNS |
| B: board boundary, V1 + argmax, FIFO 50 | **Empirically validated deadline compliance** (0 / 190 k across R1, R2, L1, K1–K3; max 16.56 ms) | RE-DERIVED |
| B: board boundary, V3 | **Empirically validated deadline compliance**. Identity-proven: 0 / 100 k, max 16.94 ms (new). Plus 0 / 1.73 M in historical runs whose identity is only asserted | §8.1, §2 |
| B: board boundary, V4 | **Empirically validated deadline compliance** for 30,000 windows (max 16.76 ms); identity-proven, outputs equal the V4 C-model | §8.2 |
| B without real-time scheduling (R0) | **Demonstrated deadline violations** (73 / 30 k) | RE-DERIVED |
| C/D: PC → board → PC (Architecture A) | **Demonstrated deadline violations** (29,866 / 30,000 late; max 71.7 ms); throughput sustained. **Demonstrated communication failure** under sustained maximum rate (link down, no recovery) | §8.3, §8.4 |
| E: → GUI update (Tk) | **Demonstrated deadline violations**: 2026-10-24 (8,866–14,489 / 30,000 late); host-only today 42% late | §2, §8.6 |
| F: → visible pixels | **Insufficient evidence** (unmeasurable without an optical sensor; adds ≥ 1 frame) | |
| G: first sample → result | Derived: T + D. Inherits the classification of D | |
| H: fault onset → stable vote | **Conditional analytic bound** only under H1 (4T + D); H1 is not satisfied in general (classifier errors) | §4.2 |
| **Complete system, end to end** | **NOT hard real-time; no defensible guarantee** | |

## 13. Limitations of this study

- **No physical sensor.** "Window ready" is emulated (PC replay or RAM preload) in every
  experiment.
- **Durations.** New runs are 30 k–100 k windows. Rare events (cf. the 19.25 ms at
  1.4 M) need longer runs.
- **Campaign cut short.** It stopped after the Ethernet failure (§8.4–8.5). GUI, PC-load,
  recovery, QUICKACK and mlock+GC were not measured physically.
- **V4 duration.** V4 has 30 k windows of evidence, versus 100 k for V3 and the historical
  1.4 M V3-type endurance run.
- **Display.** Visible-pixel latency (F) was not measurable.
- **Statistical bounds** assume stationarity and only approximately correct for dependence.
- **One board, one PC, one cable, one temperature range.**
- **Interference during runs.** The orchestrator polled the board over SSH every 30 s during
  board-boundary runs (CPU 0). The same pattern existed in the historical runs.

## 14. Reproduction

```bash
python -m pytest tests/end_to_end_rt -q
python -m tools.end_to_end_rt.audit_existing --out artifacts/experiments/end_to_end_rt/audit
python -m tools.end_to_end_rt.pc_timer_probe --n 2000 --out artifacts/experiments/end_to_end_rt/host_only
python -m tools.end_to_end_rt.diagram --out artifacts/experiments/end_to_end_rt/figures
# physical (board idle, deployments present; nothing is flashed or reconfigured):
python -m tools.end_to_end_rt.run_board stage --name seq256_vote_z7020_20261110 --tag v3_stage100k --n-total 100200
python -m tools.end_to_end_rt.run_board stage --name seq256_vote_noiseaug_z7020_20261111 --tag v4_stage30k --n-total 30200
python -m tools.end_to_end_rt.run_board roundtrip --name seq256_vote_z7020_20261110 --tag rt_periodic30k --port 50602 -- --n-total 30200
python -m tools.end_to_end_rt.check_outputs artifacts/experiments/end_to_end_rt/physical/20261220_130305_v4_stage30k artifacts/results/noiseaug_int10_20261111/csim_raw_argmax/csim_logits.txt
python -m tools.end_to_end_rt.host_experiments --out artifacts/experiments/end_to_end_rt/host_only
bash artifacts/experiments/end_to_end_rt/e2e_rt_campaign.sh   # full campaign as run
python -m tools.end_to_end_rt.collect --out artifacts/experiments/end_to_end_rt
python -m tools.end_to_end_rt.manifest --out artifacts/experiments/end_to_end_rt/evidence_manifest.json
```

The raw timestamp files (`*.npz`, about 20 MB) are gitignored, following the repository convention for the
historical raw runs. They stay in the local working tree, and their SHA-256 hashes are
recorded in `evidence_manifest.json`. All summaries, logs, figures and output checks are
committed.
