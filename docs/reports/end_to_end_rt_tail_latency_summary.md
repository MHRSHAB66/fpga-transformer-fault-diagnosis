# End-to-end real time, Phase 2 (tail latency): summary

2026-12-20 · V3 / V4 on the MYIR Z-Turn XC7Z020, PC over 100 Mb/s Ethernet · full report:
[end_to_end_rt_tail_latency.md](end_to_end_rt_tail_latency.md)

## Result

| | Phase 1 final (Python board loop, TCP) | Phase 2 final (native board loop, first of TCP + 2 UDP) |
|---|---|---|
| Timed windows | 100,000 | 100,000 (independent, frozen configuration) |
| Median | 16.37 ms | **15.52 ms** |
| p99 | 17.01 ms | **16.06 ms** |
| p99.9 | 19.28 ms | **18.03 ms** |
| Max | 30.69 ms | 49.11 ms |
| Misses (20.48 ms) | 47 (0.047 %) | **42 (0.042 %)** |
| Board processing max (DMA start → result) | 22.8 ms (Python stalls) | **15.15 ms over 250,000 windows** |
| Missing / duplicate / reordered | 0 | 0 (and 0 lost UDP datagrams in 212,000) |
| Bit-exact | yes | yes (262,600 V3 + 10,200 V4) |

## What was found

- **Board-side stalls (Phase-1 cause of 6 misses): eliminated.** The new native C loop
  replaced Python in the critical path: board processing is 15.05 ms with a total spread of
  0.1 ms. CONFIRMED (board clock).
- **Result-path delays (Phase-1 cause of 41 misses): located, not eliminated.**
  - The delay occurs before the PC's TCP stack acknowledges the packet (board-clock ACK
    probe).
  - It hits TCP and UDP copies independently, whatever the send order, so it is not the
    board's transmit queue. It sits in the PC receive path (NIC/RSS queue, interrupt/DPC).
    STRONGLY SUPPORTED. Confirmation needs ETW, i.e. admin rights.
  - Sending each result over three independent flows and using the first copy removes most
    single-flow delays: in the same run, 260 → 42, 14 → 4 and 2 → 0.
  - Some episodes delay all flows at once (a PC-wide disturbance). These remain.
- **The environment dominates.** Identical configurations ranged from 0 to 42 misses per
  10–100 k in different periods. The PC was in interactive use under memory pressure.
- **Other measurements:**
  - 32-sample chunks were as good as 64 (best median 15.40 ms); 16 was worse;
  - UDP alone is not faster than TCP;
  - Gigabit is not available with the current cable or PC (only 10/100 advertised);
  - the FPGA core is not the bottleneck, so no synthesis was proposed beyond an optional
    G1 (≈ −1.1 ms).

## Claim

> The FPGA + native board runtime produces each classification 15.05 ms (max 15.15 ms over
> 250,000 windows) after the window's last sample reaches the board, bit-exact. End to end
> through a Windows PC over Ethernet, the result is available within 20.48 ms in 99.958 % of
> 100,000 windows (median 15.5 ms, p99 16.1 ms) at the full acquisition rate. That is soft
> real time. The rare misses are caused by the PC's receive path, not by the FPGA or the
> board. A formal hard-real-time guarantee needs the decision and an alarm in the FPGA logic,
> with the PC as a non-critical monitor.

## Not achieved / not done

- Zero misses at 100 k.
- 300 k (precondition not met).
- 1 M (prepared only; needs approval and an idle PC).
- Gigabit.
- ETW / packet-capture confirmation of the PC-side mechanism.
- Visible-pixel latency.
- A hardware alarm.
