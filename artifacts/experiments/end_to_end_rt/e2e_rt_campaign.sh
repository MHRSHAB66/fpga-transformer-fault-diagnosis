#!/bin/bash
# SP-E2E-RT physical campaign (sequential; one board job at a time)
set -u
V3=seq256_vote_z7020_20261110
V4=seq256_vote_noiseaug_z7020_20261111
R="python -m tools.end_to_end_rt.run_board"
echo "== V4 stage 30k $(date)"; $R stage --name $V4 --tag v4_stage30k --n-total 30200 | tail -3
echo "== RT periodic 30k $(date)"; $R roundtrip --name $V3 --tag rt_periodic30k --port 50602 -- --n-total 30200 | tail -12
echo "== RT maxrate 10k $(date)"; $R roundtrip --name $V3 --tag rt_maxrate10k --port 50603 -- --n-total 10200 --mode maxrate | tail -12
echo "== RT gui 10k $(date)"; $R roundtrip --name $V3 --tag rt_gui10k --port 50604 -- --n-total 10200 --gui | tail -12
echo "== RT pc load 10k $(date)"; $R roundtrip --name $V3 --tag rt_pcload10k --port 50605 -- --n-total 10200 --pc-load 2 | tail -12
echo "== RT recovery 10k $(date)"; $R roundtrip --name $V3 --tag rt_recovery10k --port 50606 --board-stall-at 3000 --board-stall-ms 200 -- --n-total 10200 --pc-stall-at 6000 --pc-stall-ms 200 | tail -12
echo "== RT quickack 10k $(date)"; $R roundtrip --name $V3 --tag rt_quickack10k --port 50607 --quickack -- --n-total 10200 | tail -12
echo "== V3 stage mlock+gcoff 30k $(date)"; $R stage --name $V3 --tag v3_stage30k_mlock_gcoff --n-total 30200 --mlock --gcoff | tail -3
echo "== DONE $(date)"
