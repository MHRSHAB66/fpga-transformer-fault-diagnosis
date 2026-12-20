# End-to-end real-time optimization tools (research)

Report: `docs/reports/end_to_end_rt_optimization.md`.
Evidence: `artifacts/experiments/end_to_end_rt_optimization/`.

| File | Runs on | Purpose |
|---|---|---|
| `board/opt_server.py` | board (Python 3.6) | optimized single-process event-loop server (chunked/streamed input, i32 or packed 24-bit, `SO_BUSY_POLL`, `TCP_QUICKACK`, `SO_RCVBUF`, fast register reads, `mlockall`, GC off); `backend=sim` for PC tests |
| `board/unpack24.c` | board (gcc, built into the run directory) | exact signed 24-bit → int32 unpack |
| `pc_native/rt_client.cpp` | PC (g++ / MinGW) | native client: absolute releases, causal per-chunk availability, high-resolution timer + bounded spin, optional MMCSS "Pro Audio" threads, receive timestamps without an interpreter lock, optional UDP publication to the GUI |
| `pc_native/timer_probe.cpp` | PC | release-accuracy probe (host only) |
| `gui_monitor.py` | PC | separate GUI process, latest-result policy, skipped updates counted, four time stamps |
| `analyze.py` | PC | metrics + correctness (class, logits, vote, sequence) from raw logs |
| `run_opt.py` | PC | board orchestration (existing deployments only, temperature guard, network counters) |
| `host_runs.py`, `gil_artefact_demo.py` | PC | host-only runs with the simulated board |
| `collect.py` | PC | table + figures |
| `serial_console.py` | PC | read-only diagnostics over the USB-UART console when Ethernet is down |

## Build

```bash
cd tools/end_to_end_rt_optimization/pc_native
g++ -O2 -std=c++17 -static -o rt_client.exe rt_client.cpp -lws2_32 -lwinmm -lavrt
g++ -O2 -std=c++17 -static -o timer_probe.exe timer_probe.cpp -lwinmm -lavrt
```

Prepare the 4,096 input windows (128 MiB, gitignored):

```bash
python -c "import gzip,numpy as np; b=gzip.open('artifacts/results/fpga_rawinput_testset_20261109/fpga_testset_raw.i32.gz','rb').read(4096*32768); np.frombuffer(b,'<i4').tofile('tmp/e2e_opt/windows_4096.i32')"
```

## Run

```bash
python -m pytest tests/end_to_end_rt_optimization tests/end_to_end_rt -q

# baseline reproduction (original server + original Python client), with and without the GIL fix
python -m tools.end_to_end_rt_optimization.run_opt baseline --tag s1_baseline --n-total 3200
python -m tools.end_to_end_rt_optimization.run_opt baseline --tag s1_gilfix --n-total 3200 --gil-fix

# optimized: complete-window transport, native client
python -m tools.end_to_end_rt_optimization.run_opt opt --tag s2_full --n-total 3200 --chunk 1024 --pc-prio mmcss --spin-us 1000/200

# optimized: streamed during acquisition, packed 24-bit, busy polling, fast register reads
python -m tools.end_to_end_rt_optimization.run_opt opt --tag s2_c128_p24 --n-total 3200 --chunk 128 --fmt p24 \
    --pc-prio mmcss --spin-us 1000/200 -- busy_poll=50 fastreg=1

python -m tools.end_to_end_rt_optimization.collect
```

## Rollback

Nothing persistent is changed by these tools:
- **Board:** each run uses a new directory `/home/xilinx/e2eopt_<tag>_<ts>` holding copies of
  the scripts and the existing temperature guard. The deployed overlay is loaded from its
  unchanged deployment directory. Socket options (`SO_BUSY_POLL`, `TCP_QUICKACK`, `SO_RCVBUF`),
  `SCHED_FIFO`, affinity and `mlockall` apply only to the experiment process and end with it.
  No sysctl, interface, kernel or boot setting is touched. To remove the run directories:
  `rm -rf /home/xilinx/e2eopt_*`.
- **PC:** the client uses `timeBeginPeriod(1)` / `timeEndPeriod(1)`, `HIGH_PRIORITY_CLASS` and
  MMCSS "Pro Audio" for its own threads. All are released when the process exits. No Windows
  or adapter setting is changed.
- To return to the validated demo, use the unchanged deployment and the original
  tools/scripts. Nothing in `pynq/`, `host/`, `hls/` or the deployments was modified.
