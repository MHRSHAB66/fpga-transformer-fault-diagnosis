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
