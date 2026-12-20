"""Phase-2 orchestration (research tool, non-destructive): existing deployments only, new board run
directory per run with copies of the scripts and the 75 C temperature guard, native library built
there with the board's gcc. Evidence: artifacts/experiments/end_to_end_rt_tail_latency/physical/.

  python -m tools.end_to_end_rt_tail_latency.run_tail --server native --tag n_c64 --n-total 10200 \
      --chunk 64 --udp-port 50900 -- busy_poll=50 ack_probe=1 mlock=1
  python -m tools.end_to_end_rt_tail_latency.run_tail --server python --tag py_c64 --n-total 10200 \
      --chunk 64 -- busy_poll=50 fastreg=1 gcoff=1 mlock=1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from tools.end_to_end_rt import run_board as RB
from tools.end_to_end_rt_optimization import run_opt as RO

REPO = RB.REPO
OUT = REPO / "artifacts" / "experiments" / "end_to_end_rt_tail_latency" / "physical"
CLIENT = REPO / "tools" / "end_to_end_rt_tail_latency" / "pc_native" / "rt_client.exe"
V3 = "seq256_vote_z7020_20261110"


def board_snapshot():
    return RB.ssh("cat /proc/interrupts; ethtool -S eth0; cat /proc/net/snmp; cat /proc/net/netstat; "
                  "ip -s link show eth0; cat /sys/class/net/eth0/speed; uptime; "
                  "cat /sys/devices/system/cpu/cpu1/cpuidle/state*/usage", check=False).stdout


def new_run(tag):
    local = OUT / ("%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), tag))
    local.mkdir(parents=True, exist_ok=False)
    remote = "/home/xilinx/e2etail_%s_%s" % (tag, time.strftime("%Y%m%d_%H%M%S"))
    RB.ssh("mkdir %s" % remote)
    for f in ("tools/end_to_end_rt_tail_latency/board/native_server.py",
              "tools/end_to_end_rt_tail_latency/board/e2e_native.c",
              "tools/end_to_end_rt_optimization/board/opt_server.py", "tools/board/temp_guard.sh"):
        RB.scp_to(REPO / f, remote + "/")
    RB.ssh("chmod +x %s/*.py %s/temp_guard.sh" % (remote, remote))
    return local, remote


def main():
    argv = sys.argv[1:]
    sopts = []
    if "--" in argv:
        i = argv.index("--")
        argv, sopts = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", choices=["native", "python"], required=True)
    ap.add_argument("--name", default=V3)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-total", type=int, default=10200)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--nudge-us", type=float, default=300)
    ap.add_argument("--spin-us", default="1000/200")
    ap.add_argument("--pc-prio", default="mmcss")
    ap.add_argument("--port", type=int, default=50800)
    ap.add_argument("--udp-port", type=int, default=0)
    ap.add_argument("--udp-flows", type=int, default=1, choices=[1, 2])
    ap.add_argument("--vote-k", type=int, default=5)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--gui-port", type=int, default=50860, help="local UDP port of the GUI (outside Windows-reserved ranges)")
    ap.add_argument("--pc-load", type=int, default=0, help="number of busy processes on the PC (stress)")
    a = ap.parse_args(argv)
    dep, bit_sha, hwh_sha, t = RO.preflight(a.name)
    local, remote = new_run(a.tag)
    bit = "%s/overlay/design_1_wrapper.bit" % dep
    if a.server == "native":
        RB.ssh("cd %s && gcc -O2 -Wall -Werror -shared -fPIC -o libe2e_native.so e2e_native.c" % remote)
        opts = list(sopts) + (["udp_port=%d" % a.udp_port, "udp_flows=%d" % a.udp_flows] if a.udp_port else [])
        cmd = "python3.6 -u {r}/native_server.py {b} {p} 1 50 {r}/out {k} {o}".format(
            r=remote, b=bit, p=a.port, k=a.vote_k, o=" ".join(opts))
    else:
        cmd = "python3.6 -u {r}/opt_server.py {b} {p} 1 50 {r}/out {k} {o}".format(
            r=remote, b=bit, p=a.port, k=a.vote_k, o=" ".join(sopts))
    b0, p0 = board_snapshot(), RO.pc_net_snapshot()
    t_pc0 = time.time()
    pid = RB.launch(dep, remote, cmd, "server")
    RO.wait_listen(remote, "server")
    env = dict(os.environ)
    if a.udp_port:
        env["RT_UDP_RESULT_PORT"] = str(a.udp_port)
        env["RT_UDP_FLOWS"] = str(a.udp_flows)
    gui = None
    if a.gui:
        env["RT_GUI_UDP_PORT"] = str(a.gui_port)
        gui = subprocess.Popen([sys.executable, "-m", "tools.end_to_end_rt_optimization.gui_monitor", "--port",
                                str(a.gui_port), "--out", str(local / "gui")], cwd=str(REPO))
        time.sleep(2.0)
    loads = []
    if a.pc_load:
        code = "import time; t=time.time()+%d\nwhile time.time()<t: pass" % int(a.n_total * 0.0205 + 120)
        loads = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(a.pc_load)]
    ccmd = [str(CLIENT), "192.168.2.99", str(a.port), str(RO.WINDOWS), str(RO.N_UNIQUE), str(a.n_total),
            str(a.chunk), "i32", str(a.nudge_us), a.spin_us, a.pc_prio, str(local / "client")]
    rc = subprocess.run(ccmd, timeout=a.n_total * 0.03 + 600, env=env).returncode
    for p in loads:
        p.kill()
    if gui:
        gui.wait(timeout=120)
    RB.wait_pid(pid, poll=3, limit=300)
    b1, p1 = board_snapshot(), RO.pc_net_snapshot()
    for f in ("out", "server.out", "server_guard.log"):
        RB.scp_from("%s/%s" % (remote, f), local)
    for nm, txt in (("board_before.txt", b0), ("board_after.txt", b1), ("net_pc_before.txt", p0),
                    ("net_pc_after.txt", p1)):
        (local / nm).write_text(txt)
    net = {"board_tcp_retrans_segs": RO._delta(RO.tcp_counter(b0, "RetransSegs"), RO.tcp_counter(b1, "RetransSegs")),
           "board_tcp_in_errs": RO._delta(RO.tcp_counter(b0, "InErrs"), RO.tcp_counter(b1, "InErrs")),
           "pc_tcp_segments_retransmitted_systemwide": RO._delta(RO.pc_retrans(p0), RO.pc_retrans(p1))}
    RB.write_meta(local, kind="tail_roundtrip", server=a.server, deployment=dep, bit_sha256_board=bit_sha,
                  hwh_sha256_board=hwh_sha, board_dir=remote, board_command=cmd, client_command=ccmd, client_rc=rc,
                  temp_start_c=t, pc_start_unix=t_pc0, pc_end_unix=time.time(), net=net, n_unique=RO.N_UNIQUE,
                  udp_port=a.udp_port, udp_flows=a.udp_flows, pc_load=a.pc_load, gui=a.gui)
    from tools.end_to_end_rt_tail_latency.analyze_tail import analyze_tail
    rep = analyze_tail(local, REPO / RB.REFS[a.name], a.warmup, a.vote_k)
    print(json.dumps(rep["headline"], indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
