# End-to-end real time, Phase 2: tail-latency tools (research)

Report: `docs/reports/end_to_end_rt_tail_latency.md`.
Evidence: `artifacts/experiments/end_to_end_rt_tail_latency/`.

| File | Runs on | Purpose |
|---|---|---|
| `board/e2e_native.c` | board (gcc 7.3) | native critical loop: TCP receive, chunk assembly into the DMA buffer, DMA submit/complete (PYNQ 2.4 register sequence, bounded waits), register reads (ap_vld + argmax check), result send over TCP and optional UDP flows, ACK probe, timestamps |
| `board/native_server.py` | board (Python 3.6) | validated PYNQ setup (overlay, `cma_array` buffers, vote_k), hands PYNQ's own mappings to the C loop; `backend=sim`: register-level emulator for Linux tests |
| `pc_native/rt_client.cpp` | PC | the Phase-1 native client plus a UDP result receiver (`RT_UDP_RESULT_PORT`, `RT_UDP_FLOWS`), firewall-friendly UDP hello / keep-alive |
| `run_tail.py` | PC | board orchestration (existing deployments only, 75 C guard, board interrupt/ethtool/netstat snapshots) |
| `analyze_tail.py` | PC | contract D (TCP), UDP and first-available boundaries, board-clock ACK round trip, per-miss attribution with evidence levels |
| `collect_tail.py` | PC | comparison table, figures, SHA-256 manifest |

## Build

```bash
cd tools/end_to_end_rt_tail_latency/pc_native
g++ -O2 -std=c++17 -static -o rt_client.exe rt_client.cpp -lws2_32 -lwinmm -lavrt
```

The board library is built by `run_tail.py` in each run directory:
`gcc -O2 -Wall -Werror -shared -fPIC -o libe2e_native.so e2e_native.c`.

## Test

```bash
python -m pytest tests/end_to_end_rt_tail_latency -q                         # includes the WSL simulation if available
wsl -d Ubuntu-20.04 -e sh -c "cd /mnt/g/aut/project/fpga_fault_diagnosis && python3 tests/end_to_end_rt_tail_latency/wsl_native_sim_test.py"
```

## Run (frozen final configuration)

```bash
python -m tools.end_to_end_rt_tail_latency.run_tail --server native --tag final_100k --n-total 100200 --chunk 64 \
    --udp-port 50900 --udp-flows 2 -- busy_poll=50 mlock=1 ack_probe=1 idle_poll_ms=0.25
# V4: add --name seq256_vote_noiseaug_z7020_20261111 ; GUI: --gui (port 50860) ; PC load: --pc-load 2
# 300 k / 1 M (prepared, not run): --n-total 300200 / 1000200
python -m tools.end_to_end_rt_tail_latency.collect_tail
```

Avoid ports in the Windows-reserved ranges (`netsh int ipv4 show excludedportrange protocol=udp`) for
anything bound on the PC.

## Rollback

- Board: run directories are `/home/xilinx/e2etail_*` (`rm -rf` them to clean up). Socket
  options, SCHED_FIFO, affinity and `mlockall` end with the process.
- PC: the timer resolution and MMCSS end with the client process.
- No persistent change was made on either machine in Phase 2.
