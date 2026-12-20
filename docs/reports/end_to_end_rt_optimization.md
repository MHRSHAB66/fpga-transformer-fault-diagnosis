# End-to-end real-time optimization: PC → board → PC, V3 (and V4 check)

**Date:** 2026-12-20

**Branch:** `research/end-to-end-rt-optimization`, from `research/end-to-end-real-time` @ 0c545cf.

**Tools:** `tools/end_to_end_rt_optimization/` (README: build, run, rollback)

**Tests:** `tests/end_to_end_rt_optimization/`

**Evidence:** `artifacts/experiments/end_to_end_rt_optimization/`

**Baseline audit:** [end_to_end_real_time_audit.md](end_to_end_real_time_audit.md)

Labels:

| Label | Meaning |
|---|---|
| **MEASURED-PHYSICAL** | measured on the board and PC |
| **HOST-ONLY** | PC only; the board is simulated |
| **ANALYTIC** | derived, not measured |
| **RE-DERIVED** | recomputed from raw historical logs |

Constraints respected:
- Model, weights, quantization, golden vectors, HLS, bitstreams, deployments and presentation
  were not modified.
- No HLS or Vivado run was made.
- The board was not reflashed, rebooted (the operator power-cycled it to restore Ethernet),
  or given any kernel or persistent change.
- One temporary runtime change (`dhclient` stopped, §10) is recorded and restored.

---

## 0. Bottom line

1. **The PC → board → PC path does not meet the per-window deadline for every window.**
   - The best configuration (§7) missed **47 of 100,000 windows (0.047 %)**: median 16.37 ms,
     p99 17.01, p99.9 19.28, p99.99 24.10, **max 30.69 ms**, at most 2 consecutive misses.
   - Every window arrived in order. All 100,200 classes, logits and votes were bit-exact.
     Throughput stayed at 48.828 results/s with no backlog.
   - **Zero misses over 100,000 windows was not achieved.**
   - Breakdown of the 47 misses:
     - 41: rare delays of up to ~15 ms on the board → PC result path / PC receive path;
     - 6: board-side Python stalls of 5–7 ms;
     - 0: PC release timing.
2. **The audit's "99.6 % missed" was mostly a measurement artefact** of the Python PC client
   (§2). True miss rate of that configuration: 15–17 % (same-clock lower bound, reproduced
   physically).
   - Compared with that real baseline, the miss rate fell by a factor of about **300**.
   - The p99 fell from ≈ 37 ms to **17.0 ms**. The median fell by 2.6 ms vs the lower bound
     (18.96 → 16.37 ms).
3. **The real dominant problems, in order:**
   1. a PC-side stall that held the tail of each 32 KiB frame until the next frame (≈ 3 % of
      windows, one full period each), fixed with a 1-byte nudge;
   2. the 2.6 ms post-window transfer of a complete window at 100 Mb/s, hidden by
      **streaming each window during its own acquisition** (64-sample chunks; the same contract,
      window ready → result);
   3. a residual, environment-dependent board → PC delay that we could not remove.
4. **Largest single improvement: streaming during acquisition.** With otherwise identical
   settings the median fell 18.93 → 16.36 ms and misses fell 0.39 % → 0.03–0.05 %.
5. **V4** (own BIT `35a989a9…`, own reference): 10 / 10,000 misses, median 16.20 ms, outputs
   bit-exact.
6. **GUI** (separate process, latest-result policy):
   - window ready → render submitted: median 17.53 ms, **37 / 9,999 late (0.37 %)**;
   - 1 result skipped (counted);
   - pixel visibility not measured; at 144 Hz it adds about one or two more refresh periods
     (≈ 7–14 ms, estimate).
7. **Hard real time:** not achievable end to end with Windows + TCP over this link + CPython
   on Linux 4.14. Only the FPGA core has an analytic bound. See §11 for the strongest
   defensible claims.

---

## 1. Verifying the previous audit (RE-DERIVED + MEASURED-PHYSICAL)

| Previous claim | Verified? | Note |
|---|---|---|
| V3 board boundary: 100 k windows, 0 misses, max 16.94 ms, bit-exact | **yes** | recomputed: 0 / 100,000, max 16.941 ms; outputs re-checked 100,200 / 100,200 |
| V4 board boundary: 30 k, 0 misses, max 16.76 ms | **yes** (max 16.757 ms) | **correction: V4 median is 15.94 ms, not 16.10 ms** (the 16.10 was copied from V3) |
| PC→board→PC: 29,866 / 30,000 misses, median 20.58 ms | **numbers reproduced, interpretation wrong** | see §2 |

## 2. Why "99.6 % missed with a median of 20.58 ms": a measurement artefact plus real stalls

**Artefact (proven).**
- The original Python client spin-waits for each absolute release in its sender thread while
  holding the GIL. The receiver thread could stamp a result only when that spin ended, at the
  next window's release (+20.48 ms), or after the 5 ms switch interval.
- In the audit run, **24,151 of 30,000 results were stamped inside the next window's send
  call.** That produces the cluster at 20.48 + ~0.1 ms.
- Same-clock bounds for that run:
  - **lower bound 4,533 real misses (15.1 %)** = PC release lateness + board first byte → result
    sent, both on one clock, network ≥ minimum wire time. In 4,049 windows the board's own
    clock alone exceeds 20.48 ms.
  - upper bound 29,866.
- Reproduced:
  - HOST-ONLY with a simulated board, in a separate process: original client median
    20.57 ms with 803 / 1,500 results stamped in the next send, versus 92 with the fix
    (`host_only/gil_artefact/`);
  - MEASURED-PHYSICAL (S1): original client **2,998 / 3,000** "misses" with 2,388 stamped in
    the next send; with `sys.setswitchinterval(1e-4)`, 980 / 3,000 with 250 such stamps. The
    same-clock lower bound was about 520 in both runs.
- No phase alignment with the board's 10 ms tick: the latency distribution is identical in all
  five 2 ms phase bins. Timestamp resolution is 100 ns on the PC.

**Real misses.** The tail of a 32 KiB window frame sometimes reached the board only together
with the **next** frame:
- 917 / 30,000 frames in the audit run (~3 %);
- frame completion lands 0.2–0.6 ms before the next frame's header.

The cause was located by ablation (§5): **the PC held back the tail of the frame until its
next send.** A 1-byte no-op sent 0.3 ms after each frame removes it completely (frame-receive
max 20.5 → 3.6 ms). The suspected macb RX race in the board kernel was tested first, with
`SO_BUSY_POLL` and periodic polling while idle, and **did not** remove the stalls, so that
hypothesis was rejected. The most likely PC-side cause is the Realtek Large Send Offload. It
could not be confirmed, because changing adapter settings needs admin rights.

## 3. Preflight and Ethernet (MEASURED-PHYSICAL)

Board:
- MYIR Z-Turn XC7Z020; Linux 4.14.0-xilinx SMP PREEMPT; PYNQ 2.4 / Python 3.6.
- GEM0 (`cdns,zynq-gem`, macb driver) in `rgmii-id` mode.
- PHY **Micrel KSZ9031 (10/100/1000BASE-T)**, polled (irq=POLL).
- V3 BIT `d721ebf8…`; every run hashes the BIT on the board and the client receives the hash.
- Temperature 55–60 °C, under the 75 °C guard.

At the start the link was down on both sides (NO-CARRIER since the max-rate failure of the
audit). The operator restored it (the board was power-cycled). Link: **100 Mb/s full duplex**.

**Gigabit:**
- The board advertises 1000baseT/Full; the PC (Realtek PCIe GbE, driver 10.69.1121.2023,
  Speed & Duplex = Auto, "Auto Disable Gigabit" off) **advertised only 10/100**.
- `docs/project_status.md` records that on 2026-11-09 the link was pinned to 100 Mb/s
  **because it flapped at 1 Gb/s.**
- Both ends support Gigabit. The repeated downshift and earlier flapping point to the cable
  (missing or bad pair) or the PC PHY.
- **Gigabit was not forced** (it could cost the only management link) and **not measured.**
- Requirement: a known-good Cat5e/Cat6 cable with all four pairs, then check `ethtool eth0`
  shows `1000/Full`, then a short stability test before any timing run.
- With streaming (§6), the post-window payload is 2 KiB, so Gigabit would save only about
  0.15 ms.

## 4. What was built

| Component | Where | What changed vs. the audit tools |
|---|---|---|
| Native PC client | `pc_native/rt_client.cpp` | C++, no interpreter lock; absolute releases with a high-resolution waitable timer plus a bounded final spin (1,000 µs for the deadline-relevant last chunk, 200 µs otherwise); MMCSS "Pro Audio" threads (OS-throttled, never REALTIME class); per-chunk causal availability; result timestamped on return from `recv`; optional nudge; optional UDP publication to the GUI; packing inside the timed path |
| Optimized board server | `board/opt_server.py` | one process and one event loop on CPU 1 (SCHED_FIFO 50): no fork/IPC/ring copy; chunks written straight into the DMA input buffer, including during the previous window's FPGA compute (safe: MM2S of the previous window is idle); sleeps in `select()` when idle (never trips the 95 % RT throttle); same PYNQ `transfer()`/`wait()` calls (cache maintenance untouched); same register semantics (ap_vld checked, FPGA class checked against argmax); options: `busy_poll`, `idle_poll_ms`, `quickack`, `rcvbuf`, `fastreg`, `tx_nudge_us`, `ack_probe`, `mlock`, `gcoff`, `unpack` |
| 24-bit transport | client packs; server unpacks (numpy or C `unpack24.c`) | exact sign extension; out-of-range values rejected, not clipped; all 95,404 test windows fit in s24 |
| GUI | `gui_monitor.py` | separate process; latest-result policy; skipped updates counted; four time stamps |
| Analysis | `analyze.py`, `collect.py` | every metric re-derived from raw logs; correctness for every window |

Correctness is checked in every run (`analyze.py`):
- class and all four logits vs the V3 C-model, for every received window;
- vote vs the Python reference over the processed order;
- sequence (missing / duplicate / out of order);
- host-only tests also check exact reconstruction of every input tensor.

**Every physical run below received all windows in order, and every class, logit and vote
was bit-exact.**

## 5. Screening, 3,000 timed windows each (MEASURED-PHYSICAL, V3)

Contract D: **window complete (R_k) → result received at the PC**, deadline 20.48 ms. Every
run has 200 warm-up windows plus 3,000 timed windows, with 4,096 unique windows cycled.

| run | config | n | median | p99 | p99.9 | max | misses | bit-exact | throughput |
|---|---|---|---|---|---|---|---|---|---|
| 20261220_173304_s1_baseline_orig | original server + original Python client | 3000 | 20.58 | 37.82 | 38.27 | 41.14 | 2998 (99.9333%) | True | 48.829 |
| 20261220_173454_s1_baseline_gilfix | original server + original Python client + GIL fix | 3000 | 19.94 | 45.93 | 78.29 | 84.39 | 980 (32.6667%) | True | 48.828 |
| 20261220_173715_s2_A_full_i32 | chunk=1024 fmt=i32 prio=mmcss spin=1000 nudge=0 | no server options | 3000 | 19.27 | 37.09 | 37.28 | 39.14 | 189 (6.3000%) | True | 48.828 |
| 20261220_174502_s2_B_full_i32_bp50 | chunk=1024 fmt=i32 prio=mmcss spin=1000 nudge=0 | busy_poll=50 | 3000 | 19.13 | 32.44 | 37.00 | 37.43 | 91 (3.0333%) | True | 48.828 |
| 20261220_174758_s2_C_full_i32_bp50_idle05 | chunk=1024 fmt=i32 prio=mmcss spin=1000 nudge=0 | busy_poll=50 idle_poll_ms=0.5 | 3000 | 19.17 | 32.44 | 37.10 | 37.37 | 101 (3.3667%) | True | 48.828 |
| 20261220_175040_s2_D_full_i32_bp50_nudge300 | chunk=1024 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 | 3000 | 19.20 | 19.79 | 20.82 | 21.78 | 11 (0.3667%) | True | 48.828 |
| 20261220_175306_s2_E_c128_i32_bp50_nudge300_fastreg | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 | 3000 | 16.46 | 17.01 | 17.94 | 19.00 | 0 (0.0000%) | True | 48.828 |
| 20261220_175536_s2_F_c128_p24np_bp50_nudge300_fastreg | chunk=128 fmt=p24 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 unpack=numpy | 3000 | 17.23 | 23.15 | 28.59 | 29.64 | 58 (1.9333%) | True | 48.828 |
| 20261220_175753_s2_G_c128_i32_bp50_nudge300_fastreg_gc_mlock | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 gcoff=1 mlock=1 | 3000 | 16.62 | 18.86 | 27.64 | 29.13 | 19 (0.6333%) | True | 48.828 |
| 20261220_180152_s2_H_c128_i32_bp50_nudge_both_fastreg_gc_mlock | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 gcoff=1 mlock=1 tx_nudge_us=300 | 3000 | 16.63 | 25.90 | 37.60 | 42.02 | 66 (2.2000%) | True | 48.828 |
| 20261220_180446_s2_E2_repeat_c128_i32_bp50_nudge300_fastreg | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 | 3000 | 16.64 | 20.16 | 26.57 | 36.19 | 30 (1.0000%) | True | 48.828 |
| 20261220_180914_s2_E3_quiet_c128_i32_bp50_nudge300_fastreg | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 | 3000 | 16.61 | 20.99 | 29.74 | 31.42 | 33 (1.1000%) | True | 48.828 |
| 20261220_181301_s2_I_ackprobe_c128_i32_bp50_nudge300_fastreg | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 idle_poll_ms=0.25 ack_probe=1 | 3000 | 16.46 | 17.03 | 18.13 | 19.65 | 0 (0.0000%) | True | 48.829 |
| 20261220_181545_s2_J1_idle025_c128_i32_bp50_nudge300_fastreg | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 idle_poll_ms=0.25 | 3000 | 16.46 | 17.11 | 18.15 | 18.38 | 0 (0.0000%) | True | 48.828 |
| 20261220_181802_s2_J2_noidle_c128_i32_bp50_nudge300_fastreg | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 | 3000 | 16.46 | 17.99 | 20.02 | 20.92 | 3 (0.1000%) | True | 48.828 |
| 20261220_182019_s2_J3_idle025_c128_i32_bp50_nudge300_fastreg | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 idle_poll_ms=0.25 | 3000 | 16.49 | 18.12 | 19.32 | 27.28 | 3 (0.1000%) | True | 48.828 |
| 20261220_182249_s2_K_c64 | chunk=64 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 | 3000 | 16.36 | 17.09 | 18.15 | 18.64 | 0 (0.0000%) | True | 48.828 |
| 20261220_182506_s2_L_c256 | chunk=256 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 | 3000 | 17.01 | 19.18 | 27.20 | 36.92 | 22 (0.7333%) | True | 48.828 |
| 20261220_182728_s2_M_c512 | chunk=512 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 | 3000 | 17.59 | 18.93 | 20.07 | 21.45 | 2 (0.0667%) | True | 48.829 |
| 20261220_182943_s2_N_c128_p24c | chunk=128 fmt=p24 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 unpack=c | 3000 | 16.86 | 17.56 | 18.44 | 19.73 | 0 (0.0000%) | True | 48.828 |
| 20261220_183205_s2_O_c128_quickack | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 quickack=1 | 3000 | 16.60 | 17.80 | 20.85 | 22.42 | 5 (0.1667%) | True | 48.828 |
| 20261220_183425_s2_P_c128_nonudge | chunk=128 fmt=i32 prio=mmcss spin=1000 nudge=0 | busy_poll=50 fastreg=1 | 3000 | 16.49 | 18.29 | 21.23 | 23.41 | 7 (0.2333%) | True | 48.828 |

Findings:
1. **Native client.**
   - PC release lateness drops from a max of 46 ms (audit) to **≤ 0.36 ms** in every
     3,000-window screen, and a max of 1.29 ms in the 100 k final.
     HOST-ONLY timer probe: MMCSS + 1 ms spin gives a max of 0.123 ms over 3,000 releases,
     versus 1.27 ms for HIGH priority + 2 ms spin, and 22 ms for a normal-priority timer.
   - Removes the GIL artefact.
   - PC CPU: about 4 % of one core with complete windows or 128-sample chunks, about 9 % with
     64-sample chunks (S4: 183 s CPU in 2,052 s).
   - Board CPU on core 1: about 84 % (the event loop polls the DMA during the 15 ms compute,
     as the original driver also does).
2. **PC nudge** (1-byte no-op 0.3 ms after the frame): misses 91 → 11 for complete-window
   transport. This is the fix for the "frame tail waits for the next frame" stall.
3. **`SO_BUSY_POLL=50`** on the board: 189 → 91. It mainly removed result-path tails of up
   to 6 ms. Idle polling added nothing (101).
4. **Streaming during acquisition (largest gain):**
   - the median drops by 2.8 ms (19.2 → 16.4);
   - the post-window transfer falls from 2.59 ms (32 KiB) to 0.10 ms (64 samples, 2 KiB) or
     0.17 ms (128 samples);
   - window-ready → result is now ≈ 0.1 receive + 0.46 MM2S + 14.93 FPGA + 0.36 readout
     + ≈ 0.5 network/stacks.
5. **Chunk size:**
   - 64 or 128 is best: medians 16.36 / 16.46 ms, 0 misses in the screen;
   - 256 → 17.0 and 512 → 17.6 (more data after the window ends);
   - smaller chunks raise the packet rate (781 / 391 chunks per second).
6. **Packed 24-bit is lossless, but not useful here.**
   - numpy unpack on the ARM made results worse (58 misses, +0.8 ms median);
   - C unpack gave 0 misses, but a median 0.4 ms *higher* than int32, because unpacking the
     last chunk costs 0.39 ms on the A9;
   - with streaming, the wire is no longer the bottleneck, so **24-bit was not selected.**
7. **`TCP_QUICKACK`:** no benefit (5 misses). **Board-side nudge after each result:** no
   benefit (66, worse).
8. **GC off + `mlockall`:** cuts the board readout tail (class/vote readout p99.9
   1.80 → 0.67 ms; board last-rx → tx max 17.5 → 16.5 ms in the screen).
9. **Environment dominates the remaining tail.**
   - Identical configurations varied between runs: E 0, E2 30, E3 33, I 0, J1 0, J2 3, J3 3.
   - With an offset-free one-way split (each direction relative to its own minimum; the clock
     drift fits at ±5–6 ppm), **the remaining spikes, up to 10–25 ms, were all on the
     board → PC result path.** PC → board stayed under 0.3 ms at p99.9.
   - Cause not identified. Excluded: the GIL, PC release timing, the board's temperature
     guard, board-side nudges, and the board's DHCP client (§10). Likely candidates:
     interrupt/DPC latency on the laptop's receive path (the laptop was in normal interactive
     use), or the board's GEM transmit path.

## 6. Streaming during acquisition: contracts

- Window k is acquired over [A_k, R_k). Chunk j of window k is sent no earlier than
  A_k + (j+1)·C/50 kHz, i.e. when its last sample exists. The client enforces this; tests
  assert causality for every chunk.
- The board assembles the exact 1024 × 8 int32 tensor. No preprocessing moves: the on-FPGA
  z-score uses the complete window exactly as before.
- **Contract D (window ready R_k → result at the PC) is the same contract as in the audit.**
  Streaming changes when bytes travel, not where the clock starts or stops. It is an
  architectural optimization of the acquisition/communication path. It **is not** a faster
  transfer of a complete, already-recorded window. For a complete window that already exists
  (the replay case), the complete-window rows of §5 apply.
- First sample → result = P + D (median ≈ 36.8 ms).
- Last sample → result ≈ D.
- Sustained throughput = 48.828 results/s in every run (= release rate). Queue occupancy at
  the PC ≤ 2. No backlog.

## 7. Comparative validation and final validation (MEASURED-PHYSICAL)

Same configuration in every row: 64-sample chunks, int32, native client (MMCSS, 1 ms final
spin), PC nudge 300 µs, board `busy_poll=50 fastreg=1 gcoff=1 mlock=1`. Rows S3 (development)
and S4 (final) are **separate runs**; S4 was not used to choose anything.

| Run | Bitstream | Timed windows | Median | p99 | p99.9 | p99.99 | Max | Misses | Max consecutive | Bit-exact | Throughput |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S3 candidate | V3 `d721ebf8…` | 30,000 | 16.36 | 17.20 | 18.79 | — | 24.45 | 8 (0.027 %) | 2 | yes | 48.828 |
| S3 complete-window comparison (same settings, chunk 1024) | V3 | 10,000 | 18.93 | 19.66 | 23.62 | — | 35.76 | 39 (0.39 %) | 2 | yes | 48.828 |
| **S4 final** | V3 | **100,000** | **16.37** | **17.01** | **19.28** | **24.10** | **30.69** | **47 (0.047 %)** | 2 | **yes (100,200)** | 48.828 |
| S5 V4 check | V4 `35a989a9…` | 10,000 | 16.20 | 16.81 | 19.45 | — | 37.85 | 10 (0.10 %) | 3 | yes (V4 reference) | 48.828 |
| S6 with GUI process | V3 | 10,000 | 16.45 | 17.38 | 19.46 | — | 42.39 | 4 (0.04 %) | 2 | yes | 48.828 |

All latencies in ms (contract D).

S4 details:
- 100,200 / 100,200 received; 0 missing, duplicated or out of order.
- PC queue ≤ 2.
- Board 58.1 → 59.3 °C; 0 involuntary context switches; `mlockall` rc 0.
- First sample → result: median 36.85 ms.
- Board boundary (last chunk received → result sent, board clock): median 15.78, p99.9 16.32,
  max 22.85 ms; **6 windows over 20.48 ms.**

S4 per-stage median / p99.9 / max (ms):

| Stage | Median | p99.9 | Max |
|---|---|---|---|
| PC release lateness, last chunk | 0.000 | 0.119 | 1.288 |
| PC send call, last chunk | 0.015 | 0.105 | 0.337 |
| board: last chunk receive | 0.102 | 0.156 | 1.894 |
| board: wait for DMA | 0.011 | 0.041 | 2.288 |
| board: MM2S | 0.460 | 0.805 | 5.806 |
| board: FPGA + S2MM | 14.931 | 15.031 | 15.708 |
| board: class + vote readout | 0.361 | 0.690 | 7.440 |
| network + both stacks (rest) | 0.487 | 3.170 | 14.860 |

Miss attribution (`miss_decomposition.json`): 41 network/PC-receive, 6 board software, 0 PC
release.

**Zero-miss statistics.** 47 misses in 100,000 windows give a 95 % upper bound on the
per-window miss probability of 6.0·10⁻⁴ (independent windows), or 6.6·10⁻⁴ with the AR(1)
correction (lag-1 ρ = 0.32, n_eff ≈ 51,000).

**Run-to-run variation.** Seven 3,000-window repeats of one configuration gave 0–33 misses
(§5). Comparing two configurations with single short runs is unreliable below about 1 % miss
rate. Rankings in §5 use the median (stable to ±0.05 ms) and repeated runs, not single miss
counts.

## 8. GUI (MEASURED-PHYSICAL and HOST-ONLY)

- **Architecture.** The native client publishes each result over localhost UDP after
  timestamping it. A separate Tk process shows the latest result, updating existing widgets in
  place and showing the result's age; skipped updates are counted. The GUI cannot delay
  classification results. With the GUI running, contract D in S6 stayed at a median of
  16.45 ms with 4 / 10,000 misses.
- **MEASURED-PHYSICAL (S6, 10,000 windows, V3).**
  - 10,200 received by the GUI, 10,199 shown, **1 skipped** (replaced before it was shown).
  - Window ready → **render submitted** (`update_idletasks` returned): median 17.53, p95 18.41,
    p99 19.25, p99.9 22.15, max 26.15 ms. **37 / 9,999 shown results late (0.37 %).**
  - Inside the GUI (from the PC receive time stamp; median / p99.9 / max, ms):

    | Step | Median | p99.9 | Max |
    |---|---|---|---|
    | → GUI thread | 0.07 | 0.54 | 2.61 |
    | → widgets updated | 0.73 | 2.91 | 5.65 |
    | → render submitted | 1.06 | 5.12 | 9.75 |
- **Not measured:** actual pixel visibility. The display runs at 144 Hz (6.94 ms per frame);
  composition and scan-out add about 1–2 frames after render submission (estimate, not
  measured). **Contract E (render submitted) is not the time a person can see the result.**
- **Verdict:** the GUI cannot guarantee the 20.48 ms deadline. It is appropriate as an
  asynchronous, best-effort monitor, with the classification deadline judged at the PC
  receive point (contract D) or, better, on the board.

## 9. FPGA (ANALYTIC, read-only)

Details in `artifacts/experiments/end_to_end_rt_optimization/fpga_readonly_analysis.md`.

- The 15.0 ms core is dominated by the query-level DATAFLOW region (11.43 ms). Its
  per-query interval (4,464 cycles) equals the per-token `finish_token` (FFN + 2 layernorms),
  not attention.
- A K/V loop-flattening (≈ −1.1 ms, no new DSPs) and flattening the FFN output loops
  (≈ −5 to −7 ms, upper estimate) are plausible routes to 12–13 ms or less, bit-exact.
- Risks: DSPs are at 95 %, and the post-route WNS is only +0.135 ns.
- **Not needed for D**: the measured board path is about 16.3 ms with a 4 ms margin. The
  remaining misses come from rare system stalls, not from the FPGA. No synthesis was launched.

## 10. Runtime changes and rollback

- **Board `dhclient`.** After the reboot it sent DHCPDISCOVER every 3–12 s on the direct link
  (no DHCP server) and restarted `systemd-resolved` 56 times in 12 min. It was stopped
  temporarily at 2019-11-15 00:53 UTC board time; the board's address 192.168.2.99 is a static
  `eth0:1` alias, independent of DHCP. Stopping it **did not** remove the result-path spikes
  (E3). Restored after the experiments with the identical command line
  (`runtime_changes/`).
- **Everything else** was per-process and ended with the process: socket options, SCHED_FIFO,
  affinity, `mlockall`, the timer resolution, MMCSS.
- Nothing was written to persistent configuration on either machine. Board run directories
  are `/home/xilinx/e2eopt_*`.

## 11. Real-time claims

| Claim | Status |
|---|---|
| Sustained throughput ≥ 48.828 windows/s, no backlog, no loss | **Measured** (every run; 100 k final) |
| Bit-exact classes, logits, votes on the PC→board→PC path (V3, V4) | **Measured** (100,200 + 10,200 windows) |
| Reduced latency (median 19.94 ms, original server + GIL-fixed Python client → 16.37 ms; same-clock lower bound of the audit baseline 18.96 ms) | **Measured** |
| Reduced tail latency (p99 ≈ 37 → 17.0 ms; real miss rate 15 % → 0.047 %) | **Measured** |
| Zero observed deadline misses on the PC→board→PC path | **No** (47 / 100,000) |
| Empirical deadline compliance at the board boundary (window in RAM → class + vote) | **Yes, earlier audit**: 0 / 100,000 (V3) and 0 / 30,000 (V4) with the timed loop on the board; in this study's PC-fed runs the board boundary had 6 / 100,000 over 20.48 ms (Python stalls of 5–7 ms) |
| Analytically guaranteed hard real time | **Only the FPGA core** (15.02–15.04 ms, HLS schedule) |

Why no end-to-end bound exists:
- Windows (interrupt/DPC and scheduling latency, unbounded);
- TCP over a NIC/driver pair that demonstrably holds packets (§2, §5);
- Linux 4.14 without PREEMPT_RT, plus CPython on the ARM (unbounded stalls observed, 5–7 ms);
- the PYNQ busy-poll DMA driver.

None of these has a derivable worst case.

**Minimum changes for a formal end-to-end guarantee** (Architecture C of the audit):
1. Take the PC and Linux out of the critical path.
2. Sensor/ADC samples streamed into the PL.
3. Window assembly in PL.
4. A hardware alarm driven from the PL vote register.
5. A PL watchdog plus cycle-counter timestamps.
6. The PC becomes a non-critical display.

With the decision in the PL, the bound is acquisition + 15.04 ms + a few cycles, and it can be
derived from the HLS schedule.

## 12. Reproduction

See `tools/end_to_end_rt_optimization/README.md`. Exact commands for every run are in each
run's `run_meta.json` (`board_command`, `client_command`). Table and figures:
`python -m tools.end_to_end_rt_optimization.collect`. Evidence hashes:
`artifacts/experiments/end_to_end_rt_optimization/evidence_manifest.json`.
