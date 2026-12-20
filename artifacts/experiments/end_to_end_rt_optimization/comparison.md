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
| 20261220_183700_s3_cand_c64_30k | chunk=64 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 gcoff=1 mlock=1 | 30000 | 16.36 | 17.20 | 18.79 | 24.45 | 8 (0.0267%) | True | 48.828 |
| 20261220_184834_s3_full_window_10k | chunk=1024 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 gcoff=1 mlock=1 | 10000 | 18.93 | 19.66 | 23.62 | 35.76 | 39 (0.3900%) | True | 48.828 |
| 20261220_185358_s4_final_c64_100k | chunk=64 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 gcoff=1 mlock=1 | 100000 | 16.37 | 17.01 | 19.28 | 30.69 | 47 (0.0470%) | True | 48.828 |
| 20261220_193007_s5_v4_c64_10k | chunk=64 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 gcoff=1 mlock=1 | 10000 | 16.20 | 16.81 | 19.45 | 37.85 | 10 (0.1000%) | True | 48.828 |
| 20261220_193452_s6_gui_c64_10k | chunk=64 fmt=i32 prio=mmcss spin=1000 nudge=300 | busy_poll=50 fastreg=1 gcoff=1 mlock=1 | 10000 | 16.45 | 17.38 | 19.46 | 42.39 | 4 (0.0400%) | True | 48.828 |
