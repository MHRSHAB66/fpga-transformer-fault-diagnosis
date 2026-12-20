# End-to-end real-time, Phase 2: tail latency (V3, V4)

**Date:** 2026-12-20

**Branch:** `research/end-to-end-rt-tail-latency`, from `research/end-to-end-rt-optimization`
@ 0094041.

**Tools:** `tools/end_to_end_rt_tail_latency/` (README: build, deploy, run, rollback)

**Tests:** `tests/end_to_end_rt_tail_latency/`

**Evidence:** `artifacts/experiments/end_to_end_rt_tail_latency/`

**Previous reports:**
- [end_to_end_rt_optimization.md](end_to_end_rt_optimization.md)
- [end_to_end_real_time_audit.md](end_to_end_real_time_audit.md)

Labels:

| Label | Meaning |
|---|---|
| MEASURED-PHYSICAL | measured on the board and PC |
| SIMULATED | Linux/WSL with a register-level emulator; never hardware evidence |
| ANALYTIC | derived, not measured |

Constraints respected:
- No bitstream, weights, quantization, HLS, golden vector, deployment, presentation or `main`
  change.
- No reboot, reflash, kernel, privileged network or persistent change.
- No synthesis.

---

## 0. Bottom line

1. **Zero misses over 100,000 windows was NOT achieved.**
   - In the independent, frozen final V3 run (S4), the application received the first copy
     of the result late in **42 / 100,000 windows (0.042 %)**: median 15.52 ms, p99 16.06,
     p99.9 18.03, max 49.1 ms. TCP alone: 260 misses.
   - Every window arrived. All 100,200 classes, logits and votes were bit-exact. All 100,200
     UDP records were byte-identical to TCP. Throughput was 48.828 results/s.
   - At the deadline this is **not better than Phase 1 (47 / 100,000)**, because that
     evening's PC environment was noisier.
   - **No 300 k run** (its precondition was zero misses at 100 k).
   - **No 1 M run** (prepared only; needs approval).
2. **Confirmed: the native board runtime eliminated the board-side stalls.**
   - Across **250,000** native windows (11 runs), board processing (DMA start → result sent)
     had a median of 15.05 ms and **never exceeded 15.15 ms** (V4: 14.96 ms).
   - Python board runs in the same session: 815 / 20,000 windows over 16 ms, max 22.8 ms
     (the Phase-1 7.4 ms readout stall reproduced).
   - MM2S 0.46 → 0.085 ms; class/vote readout 0.36 → 0.003 ms.
3. **The remaining misses are on the PC side.**
   - In the final run, 244 of the 260 TCP misses were delayed **before the PC's TCP stack
     acknowledged the result** (board-clock ACK probe).
   - TCP and UDP copies of the same window were delayed **independently** most of the time,
     whatever the send order. This excludes a board transmit-queue stall and points to the
     PC receive path (NIC/RSS queue, interrupt/DPC) — **strongly supported, not confirmed**
     (ETW needs admin).
   - Some episodes delay **all** flows together (e.g. windows 4044–4051 and 82125–82161
     of the final run): a PC-wide disturbance.
   - Redundant result flows remove the independent delays, not the PC-wide episodes.
4. **Variation between runs exceeds the effect of most single options.** Identical
   configurations gave 0, 4, 9, 28, 42 first-available misses per 10–100 k in different
   periods. The PC was in normal interactive use with heavy memory pressure (≈ 3.3 GB in
   Windows memory compression) — a suspected, unconfirmed factor.
5. **Best measured (V3, MEASURED-PHYSICAL):**
   - median 15.37 ms (V4) / 15.40 ms (V3, 32-sample chunks);
   - p99.9 15.82 ms (S2c, 10 k);
   - 0 misses in four 10 k runs (S2c, S2e, S6 and, for TCP alone, S2e);
   - best 30 k: 4 misses;
   - best 100 k: 42.
6. **GUI** (separate process, physical, S6b):
   - render submitted: median 16.68 ms, 0.37 % late (inherits the network episodes);
   - **0 skipped** updates;
   - inside the GUI, received → render submitted: median 0.97 ms, max 4.1 ms;
   - pixels not measured.
7. **Hard real time end to end: no.** Only the FPGA core has an analytic bound. The native
   board loop is now near-deterministic in measurement (0.1 ms spread over 250 k windows),
   but it is not analytically bounded (Linux 4.14, no PREEMPT_RT).

---

## 1. Independent audit of Phase 1

| Item | Result |
|---|---|
| Phase-1 final run recomputed from raw logs | 47 / 100,000 misses, median 16.37 ms, max 30.69 ms. **Confirmed.** |
| Correctness | 100,200 / 100,200 classes, logits and votes equal the references. **Confirmed.** |
| Bitstream identity | V3 `d721ebf8…` hashed on the board in every run and echoed to the client. **Confirmed.** |
| Causality of progressive transmission | The client never sends chunk j of window k before A_k + (j+1)·C/50 kHz. This is asserted for every chunk in the host tests. The input is a **simulated acquisition schedule** of recorded MAFAULDA windows, **not a physical sensor**. |
| Stage 1 reproduction (10,200 windows, same configuration) | median 16.37 ms (identical), 1 miss, bit-exact. **Reproduced.** |
| Measurement boundary of the native client | `t_rx` is taken right after `recv()` returns in a dedicated thread, i.e. boundary **C** (application received). A, the arrival at the NIC, and B, availability in the socket buffer, are not observable without admin tracing. |

**Correction of the Phase-1 wording about the old Python client.** Phase 1 called the
audit's 99.6 % a "measurement artefact". More precisely:
- for **that** client, the delay was real at boundary C: its receiver thread could not run
  until the sender's spin released the GIL;
- what Phase 1 established is that the delay was **caused by the test client's own design**,
  not by the network or the board, and that boundary B was reached earlier (same-clock lower
  bound: 15.1 %).

Both statements are kept. The native client removes the cause.

The boundaries used in this phase:

| Boundary | Meaning | Measured? |
|---|---|---|
| C | the application has the result (native client, TCP) | primary contract D, as in Phase 1 |
| C′ | the application has the result over the redundant UDP flows | yes |
| C* | first of C and C′ (identical records, byte-compared) | yes, reported separately |
| E | classification available to its consumer (GUI process) | yes |
| F | render submitted | yes |
| G | visible pixels | **not measured** |

## 2. Forensics of the 47 Phase-1 misses (MEASURED-PHYSICAL, re-analysed)

`forensics/phase1_final_100k_forensics.json`

| Group | Count | Evidence | Status |
|---|---|---|---|
| board → PC result path | 41 | Board processing normal. The offset- and drift-free one-way excess is on the downlink (clock-rate difference fitted at ±6 ppm). The 192 downlink excesses over 2 ms are **clustered in time**: 99 in the first 300 s, 65 in the last 100 s, long quiet periods between them; P(spike after a spike) is 7.8 % vs a base rate of 0.19 %. No strong phase relation to the incoming chunk grid. | **Strongly supported:** environmental, episodic. Mechanism resolved in §4. |
| board processing | 6 | Board clock alone exceeds 20.48 ms. Fixed stall sizes: ≈ 5.2 ms inside MM2S and ≈ 7.3 ms inside class/vote readout (16 board stalls over 17 ms; several pairs exactly ≈ 2,159 windows = 44.2 s apart). GC off, memory locked. | **Confirmed** location (board clock). Mechanism: stalls of the Python process (not GC). Removed by the native runtime (§3). |
| PC release | 0 | Last-chunk release lateness max 1.29 ms. | **Confirmed** not a cause. |

## 3. Native board runtime (Phase B)

**Approach D/A (hybrid).**
- Python 3.6 uses the validated driver (`fault_classifier.HardwareBackend`) only for setup:
  overlay load, `Xlnk.cma_array` buffers, `vote_k`, socket accept and hello, scheduling,
  `mlockall`.
- `e2e_native.c` then runs the **entire critical loop**: TCP reception, chunk assembly
  straight into the DMA input buffer, DMA submission and completion, register reads, result
  serialization and sending, and timing instrumentation.
- The ctypes call releases the GIL; no Python executes per window.

**Safety and equivalence:**
- No device is opened and nothing is mapped. The C code uses the virtual addresses of
  **PYNQ's own** `/dev/mem` mappings (`dma.mmio.array`, `ip.mmio.array`) and the
  `cma_array` buffers.
- The buffers were verified on the board to be **non-cacheable** (`cacheable=0`). PYNQ's
  `flush()`/`invalidate()` are therefore no-ops on this image, and the wrapper refuses to run
  if a buffer is cacheable.
- Register sequence identical to `pynq/lib/dma.py` (PYNQ 2.4, read on the board):
  - S2MM armed before MM2S;
  - +0x18 address, +0x28 length;
  - running and idle checks;
  - completion by the idle bit.
- Additions: error bits 4–6 are checked; every DMA wait is bounded (100 ms); the
  idle-deassert guard is recorded.
- Register semantics: `pred_class` ap_vld checked (clear-on-read), the FPGA class must equal
  the first-max argmax of the logits, and the vote ap_vld is checked, all in the driver's
  read order.
- Allocation-free: preallocated rows and record buffer; no per-window `malloc`.

**Verification before hardware (SIMULATED).** `wsl_native_sim_test.py` (WSL Ubuntu 20.04,
gcc 9.4) builds the same C file with `-Wall -Werror` and drives it against a register-level
emulator of the DMA and the IP. Checks:
- sequence;
- class and logits vs the C-model;
- vote vs the reference;
- exact input-tensor reconstruction for 1024-, 64- and 32-sample chunks;
- byte-identical UDP vs TCP records;
- ACK-probe consistency;
- a malformed chunk order aborts.

On the board it is built with gcc 7.3 `-Wall -Werror`.

**Effect (MEASURED-PHYSICAL).**

| Board stage (board clock, ms) | Python runtime (S1, 10 k) | Native runtime (S4, 100 k) |
|---|---|---|
| MM2S (median / p99.9 / max) | 0.460 / 0.802 / 0.856 | **0.085 / 0.104 / 0.142** |
| FPGA + S2MM | 14.931 / 15.043 / 15.922 | 14.961 / 14.980 / 15.061 |
| class + vote readout | 0.361 / 0.698 / 1.384 (control S2d: max **7.380**) | **0.003 / 0.006 / 0.068** |
| processing, DMA start → result sent | median 15.77, > 16 ms in 815 / 20 k Python windows, max 22.82 | **median 15.05, max 15.15 over 250 k native windows; 0 > 16 ms** |

The FPGA + S2MM median rises by 0.03 ms in the native loop. Completion is now detected within
microseconds, so the S2MM measurement includes no Python polling slack. The underlying
hardware is unchanged.

- In every native run, **board processing (DMA start → result sent) never stalled**.
  Board-side delays seen afterwards are only **queueing behind an earlier late window**,
  which the attribution now separates (§4).
- One run (S2b) contained a single ≈ 0.5 s PC-side episode: the MMCSS sender thread was
  released up to 24 ms late, and 30 misses followed. This was neither a board nor a network
  problem.

## 4. Result path (Phase C)

**Instrumentation added:**
- a board-clock result round trip: board TCP send → PC's ACK seen on the board, via
  `SIOCOUTQ`;
- a parallel UDP result path. Every result is sent over TCP and over one or two UDP flows
  (different board source ports). The send order alternates per window. The PC client
  timestamps each path in its own thread, and every UDP record is byte-compared with the TCP
  record.

**Findings (S2, 10,000 windows, native, TCP + 1 UDP):**
- Board RTT spikes (up to 17 ms) coincide with the late results (69 of 73 misses). So the
  delay happens **before the PC's TCP stack acknowledged the data**: on the wire, in the
  board's NIC, or in the PC's NIC/driver/interrupt path. It is not in the PC application
  after TCP.
- **Not a board transmit-queue stall.** When the TCP record was late, the UDP record of the
  same window was usually on time, *whichever was sent first*: UDP also late in only 9 of 74
  windows where UDP was sent first, and 8 of 46 where TCP was sent first. A stalled GEM TX
  ring delays later packets too.
- **Packets of different flows are delayed independently.** This is consistent with
  receive-side scaling on the PC's Realtek NIC (4 RSS queues; different flows hash to
  different queues and CPUs), plus occasional long interrupt/DPC activity on one core.
  **Strongly supported, not confirmed:** confirming it needs ETW/WPR tracing, which requires
  admin rights.
- **Countermeasure: path redundancy.** The application takes the first of the identical
  records (C*). Missing copies are counted, duplicates are discarded and counted, and
  nothing stale can be used, because each record carries its window sequence number.

| Transport (native board, 64-sample chunks) | Runs | Result |
|---|---|---|
| TCP only | S2b (10 k), S3b (30 k) | 30 and 5 misses |
| TCP + 1 UDP | S2 (10 k) | TCP 73, UDP 76, **first-available 9** |
| TCP + 2 UDP (different board source ports) | S2c (10 k), S3a (30 k), S4 (100 k) | first-available **0**, **4**, **42** (TCP alone 2, 14, 260 in the same runs) |
| UDP alone | same runs | 5, 28, 985 misses; **never** a missing datagram (0 / 212,000 windows) |

- **Most reliable:** the first of TCP + 2 UDP.
- In every same-run comparison it had fewer misses than TCP alone: 0 vs 2, 4 vs 14,
  42 vs 260.
- UDP alone was **not** faster than TCP.
- No UDP datagram was ever lost on this direct link, and all UDP records were byte-identical
  to TCP.
- TCP remains the reliable fallback and the reference path.

## 5. Progressive acquisition refinement (Phase E)

| Chunk (samples) | Chunks per second | Run | Median | p99.9 | First-available misses / 10 k | Note |
|---|---|---|---|---|---|---|
| 1024 (complete window) | 48.8 | Phase 1 S3 (10 k, Python board) | 18.93 | 23.62 | 39 (TCP) | baseline: 2.6 ms post-window transfer |
| 64 | 781 | S2c | 15.49 | 15.82 | 0 | selected (frozen) |
| 32 | 1,563 | S2e | **15.40** | 15.85 | 0 | 0 TCP misses too; not repeated at 30 k |
| 16 | 3,125 | S2f | 15.37 | 22.71 | 23 | **worse**: TCP and UDP late *together*; the packet and ACK rate loads the receive path |

Per-window first-sample → result = acquisition (20.48 ms) + D; e.g. median 36.0 ms at
64-sample chunks.

**Every chunk is sent no earlier than its last sample's acquisition time.** This is enforced
by the client and checked in the tests. The final chunk is never pre-released. Non-uniform
chunking was not pursued: the post-window remainder is already ≈ 0.07 ms on the board.

## 6. Network hardware (Phase D)

- Unchanged from Phase 1.
- The board PHY is a KSZ9031 (1000BASE-T) and advertises 1000/Full.
- The PC (Realtek PCIe GbE) advertises only 10/100 on this link, and the link flapped at
  1 Gb/s in 2026-11. So the link is 100 Mb/s full duplex.
- **Requirement for a Gigabit test:**
  1. a known-good **Cat5e/Cat6 cable with all four pairs**;
  2. a direct connection (no adapter);
  3. confirm `1000/Full` on both ends (`ethtool eth0`, Windows adapter status);
  4. a 10-minute stability check before timing runs.
- With streaming, only 2 KiB remains after the window ends, so Gigabit would save about
  0.15 ms. **It would not remove the stalls**, which are not bandwidth-related.

## 7. Host scheduling (Phase F)

- PC release lateness (MMCSS + 1 ms spin) stayed under 0.36 ms in every run, except one
  ≈ 0.5 s episode in S2b with lateness up to 24 ms.
- Antivirus, power plans and adapter settings were **not** changed (not permitted / needs
  admin).
- Operational requirements of the final configuration:
  - Windows 11 with no admin rights;
  - MMCSS "Pro Audio" threads;
  - `timeBeginPeriod(1)` while running;
  - about 9 % of one CPU core;
  - an isolated, direct Ethernet link.

## 8. FPGA (Phase G, ANALYTIC)

`fpga_proposal_for_approval.md`.

- Not justified for the current deadline: board processing is 15.05 ms at p99.9 15.075 ms.
- G1 (K/V loop flattening, ≈ −1.1 ms, no DSPs) is proposed for approval.
- No synthesis was launched.

## 9. Final validation, V4, GUI, robustness

GUI details (S6b, MEASURED-PHYSICAL):
- 10,200 received, 10,200 shown, 0 skipped.
- Window ready → render submitted: median 16.68, p99 18.21, p99.9 24.97, max 37.46 ms;
  37 / 10,000 late.
- Inside the GUI: received → GUI thread 0.07 ms; → widgets updated 0.68 ms; → render
  submitted 0.97 ms (median; max 4.1 ms).
- The GUI runs outside the classification path: classification misses in that run (28)
  are network episodes, not GUI cost.
- Visible pixels were not measured (144 Hz display; about 1–2 more frames, estimated).
- **Board-local alarm architecture: not implemented** (no alarm output in the bitstream).

| Run (all V3 unless noted) | Timed windows | First-available median / p99 / p99.9 / max (ms) | First-available misses | TCP misses | Bit-exact |
|---|---|---|---|---|---|
| **S4 final, frozen** | **100,000** | 15.52 / 16.06 / 18.03 / 49.11 | **42 (0.042 %)**, max 4 consecutive | 260 | yes (100,200) |
| S5 V4 (`35a989a9…`, V4 reference) | 10,000 | 15.37 / 16.68 / 25.75 / 35.31 | 32 | 32 | yes |
| S6b GUI process enabled | 10,000 | 15.67 / 16.73 / 23.98 / 36.51 | 28 | 28 | yes |
| S7 PC load: 2 busy processes | 10,000 | 15.59 / 19.03 / 22.05 / 34.00 | 22 | 22 | yes |
| S6 (GUI process **failed to start**: port in a Windows-reserved range; kept as an extra run, **not** GUI evidence) | 10,000 | 15.50 / 15.72 / 16.06 / 16.77 | 0 | 0 | yes |

S4 details:
- 95 % upper bound on the per-window miss probability (first-available): 5.4·10⁻⁴
  (independent windows); 6.4·10⁻⁴ AR(1)-adjusted (ρ = 0.45).
- Board 58.2 → 58.9 °C. 0 board TCP retransmissions, 0 InErrs.
- PC CPU 218 s / 2,094 s (≈ 10.4 % of one core). Board CPU 1 ≈ 79 %.
- Timeline: two episodes contain most misses, at about 83 s and about 1,680 s
  (`figures/fig02_final_timeline.png`).

**V4.**
- The native runtime works unchanged with V4: 14.89 ms median processing (V4's core is
  0.16 ms faster), bit-exact against V4's own reference.
- Its 32 misses all came from the same PC-side result-path delays. The run fell in a noisy
  period: TCP, UDP and first-available were each 32, i.e. all late together.

**Robustness.**
- With two busy PC processes: 22 / 10 k, p99 19.0 ms.
- With the GUI: 28 / 10 k.
- Both are in the same range as the nominal runs of that evening (0–42 per 10–100 k), so
  they do not show a clear additional effect.
- Board-side load was not added (not needed: the board path is not the problem, and adding
  it would risk the only management link).

**300 k / 1 M.**
- Not run: zero misses at 100 k was not achieved.
- Prepared: `run_tail --n-total 300200` / `--n-total 1000200` (≈ 103 min / 5.7 h of
  acquisition). A 1 M run needs your approval and an otherwise idle PC.

### All Phase-2 runs (re-derived from raw logs)

| run | server | bitstream | chunk | UDP flows | n | TCP median | TCP p99.9 | TCP max | TCP misses | first-available median | p99 | p99.9 | max | first-available misses | bit-exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_repro_py_c64_10k | python | V3 | 64 | 0 | 10000 | 16.37 | 18.09 | 21.19 | 1 | - | - | - | - | - | True |
| s2_native_c64_dual_10k | native | V3 | 64 | 1 | 10000 | 15.54 | 29.18 | 41.46 | 73 | 15.54 | 15.96 | 19.60 | 28.19 | 9 | True |
| s2b_native_tcp_only_10k | native | V3 | 64 | 0 | 10000 | 15.50 | 29.70 | 50.27 | 30 | - | - | - | - | - | True |
| s2c_native_tcp_udp2_10k | native | V3 | 64 | 2 | 10000 | 15.49 | 17.48 | 24.16 | 2 | 15.49 | 15.70 | 15.82 | 18.56 | 0 | True |
| s2d_python_control_10k | python | V3 | 64 | 0 | 10000 | 16.43 | 22.36 | 40.73 | 25 | - | - | - | - | - | True |
| s2e_native_c32_udp2_10k | native | V3 | 32 | 2 | 10000 | 15.40 | 17.20 | 19.58 | 0 | 15.40 | 15.61 | 15.85 | 17.44 | 0 | True |
| s2f_native_c16_udp2_10k | native | V3 | 16 | 2 | 10000 | 15.39 | 22.74 | 42.84 | 23 | 15.37 | 16.94 | 22.71 | 42.80 | 23 | True |
| s3a_cand_native_c64_udp2_30k | native | V3 | 64 | 2 | 30000 | 15.50 | 18.39 | 28.31 | 14 | 15.50 | 15.71 | 15.97 | 21.77 | 4 | True |
| s3b_native_c64_tcponly_30k | native | V3 | 64 | 0 | 30000 | 15.50 | 18.55 | 24.78 | 5 | - | - | - | - | - | True |
| s4_final_native_c64_udp2_100k | native | V3 | 64 | 2 | 100000 | 15.52 | 23.62 | 49.10 | 260 | 15.52 | 16.06 | 18.03 | 49.10 | 42 | True |
| s5_v4_native_udp2_10k | native | V4 | 64 | 2 | 10000 | 15.40 | 25.77 | 35.36 | 32 | 15.37 | 16.68 | 25.75 | 35.31 | 32 | True |
| s6_gui_native_udp2_10k | native | V3 | 64 | 2 | 10000 | 15.50 | 18.08 | 20.40 | 0 | 15.50 | 15.72 | 16.06 | 16.77 | 0 | True |
| s7_pcload2_native_udp2_10k | native | V3 | 64 | 2 | 10000 | 15.61 | 22.11 | 34.05 | 22 | 15.59 | 19.03 | 22.05 | 34.00 | 22 | True |
| s6b_gui_native_udp2_10k | native | V3 | 64 | 2 | 10000 | 15.69 | 23.98 | 36.56 | 28 | 15.67 | 16.73 | 23.98 | 36.51 | 28 | True |

## 10. Real-time classification

| Statement | Status |
|---|---|
| Average throughput sufficient for real time (48.828 windows/s, no backlog, no loss) | **Measured**, every run |
| Bit-exact outputs end to end, V3 and V4 | **Measured** (262,600 V3 + 10,200 V4 windows in Phase 2) |
| Empirical deadline compliance PC → board → PC | **99.958 %** (final 100 k, first-available); soft real time |
| Zero observed misses | only in individual 10 k runs (S2c, S2e, S6); **not** at 30 k or 100 k |
| Firm real time (a late result is useless but not harmful, misses rare and counted) | plausible description of the monitoring use; not a guarantee |
| Board processing, native (DMA start → result sent) | **empirically** 15.05–15.15 ms over 250 k windows; no analytic bound (Linux 4.14, no PREEMPT_RT) |
| FPGA core | **analytic** 15.02–15.04 ms under: 100 MHz FCLK, post-route timing met, unstalled input stream at one word per cycle, output accepted (S2MM armed first). DDR/HP contention and DMA latency are outside this bound and are measured instead (MM2S 0.085 ms, max 0.142 ms) |
| End-to-end hard real time | **No** |

**What prevents it:**
- the PC: Windows interrupt/DPC and receive-path delays, with no derivable bound; episodes
  of 5–50 ms observed;
- the Ethernet/TCP/UDP path over a NIC/driver pair with no timing guarantee;
- Linux 4.14 SMP PREEMPT and user space on the board;
- no physical sensor: acquisition is simulated from recorded windows.

**Minimum changes for a formal guarantee:**
1. ADC → PL window assembly;
2. classification and vote in the PL (already);
3. an alarm output driven by the PL from the vote register;
4. a PL watchdog;
5. the PC and Linux only for asynchronous monitoring.

The bound is then acquisition + 15.04 ms + a few cycles, from the HLS schedule. **Not
implemented:** no alarm output exists in the current bitstream, and no sensor-to-alarm path
was validated.

## 11. Measurement notes and failed or excluded items

- S6: the GUI process could not bind UDP 50907 (Windows-reserved range 50872–50971). Kept
  with a `FAILED_GUI_NOT_RUNNING.md` note, repeated as S6b.
- An SSH status check touched the board during S2e (once, about 1 s).
- The previous agent session ended during S4. The PC runner and client processes continued
  undisturbed, and the run completed normally (100,200 / 100,200).
- Test flakiness: the Windows loop-back test of the Phase-1 client failed 2 of 4 times with
  `MemoryError` in the simulated server while the WSL VM was running (PC memory pressure).
  It passed in isolation and in 2 full runs (31 / 31). Not a code fault.
- No Gigabit, PREEMPT_RT, ETW or packet-capture experiments: these need a cable, a kernel
  change, or admin rights.

## 12. Rollback

- Every board run uses a new directory `/home/xilinx/e2etail_*` (copies of the scripts and
  the existing 75 °C guard; the native library is built there).
- Socket options, `SCHED_FIFO`, affinity and `mlockall` are per process. On the PC the
  client's timer resolution and MMCSS end with the process.
- No persistent change was made on either machine in Phase 2.
- To remove the run directories: `rm -rf /home/xilinx/e2etail_*`.
- The validated demo and deployments are untouched.
