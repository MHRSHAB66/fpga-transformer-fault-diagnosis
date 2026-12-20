"""Orchestrate the optimization experiments on the Z-Turn (research tool, non-destructive).

Reuses the audited helpers of tools.end_to_end_rt.run_board (existing deployments only; new
board directory per run with copies of the research scripts and the 75 C temperature guard;
nothing flashed, installed or reconfigured). Evidence goes to
artifacts/experiments/end_to_end_rt_optimization/physical/<ts>_<tag>/.

  # optimized server + native client
  python -m tools.end_to_end_rt_optimization.run_opt opt --tag s2_c128_p24 --n-total 3000 \
      --chunk 128 --fmt p24 -- busy_poll=50 fastreg=1
  # original server + original Python client (baseline reproduction), new evidence dir
  python -m tools.end_to_end_rt_optimization.run_opt baseline --tag s1_baseline --n-total 3200
  # original server + original Python client with the GIL fix (switch interval)
  python -m tools.end_to_end_rt_optimization.run_opt baseline --tag s1_gilfix --n-total 3200 --gil-fix
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from tools.end_to_end_rt import run_board as RB

REPO = RB.REPO
OUT = REPO / "artifacts" / "experiments" / "end_to_end_rt_optimization" / "physical"
CLIENT = REPO / "tools" / "end_to_end_rt_optimization" / "pc_native" / "rt_client.exe"
WINDOWS = REPO / "tmp" / "e2e_opt" / "windows_4096.i32"
N_UNIQUE = 4096
V3 = "seq256_vote_z7020_20261110"


def preflight(name):
    busy = RB.ssh("pgrep -af 'fpga_|rt_stage_runner|e2e_rt_server|opt_server' | grep -v pgrep || true"
                  ).stdout.strip()
    if busy:
        raise RuntimeError("board busy:\n" + busy)
    return RB.preflight(name)


def board_net_snapshot():
    r = RB.ssh("cat /proc/net/snmp; cat /proc/net/netstat; ip -s link show eth0; "
               "cat /sys/class/net/eth0/speed /sys/class/net/eth0/duplex", check=False)
    return r.stdout


def pc_net_snapshot():
    try:                                     # netstat -s occasionally hangs on this PC: bounded
        r = subprocess.run(["netstat", "-s", "-p", "tcp"], capture_output=True, text=True, timeout=15)
        return r.stdout
    except subprocess.TimeoutExpired:
        return "netstat timeout"


def tcp_counter(snmp_text, name):
    lines = [l.split() for l in snmp_text.splitlines() if l.startswith("Tcp:")]
    if len(lines) >= 2 and name in lines[0]:
        return int(lines[1][lines[0].index(name)])
    return None


def pc_retrans(text):
    m = re.search(r"Segments Retransmitted\s*=\s*(\d+)", text)
    return int(m.group(1)) if m else None


def new_run(tag):
    local = OUT / ("%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), tag))
    local.mkdir(parents=True, exist_ok=False)
    remote = "/home/xilinx/e2eopt_%s_%s" % (tag, time.strftime("%Y%m%d_%H%M%S"))
    RB.ssh("mkdir %s" % remote)
    for f in ("tools/end_to_end_rt_optimization/board/opt_server.py",
              "tools/end_to_end_rt_optimization/board/unpack24.c",
              "tools/end_to_end_rt/board/e2e_rt_server.py", "tools/board/temp_guard.sh"):
        RB.scp_to(REPO / f, remote + "/")
    RB.ssh("chmod +x %s/*.py %s/temp_guard.sh" % (remote, remote))
    return local, remote


def wait_listen(remote, log):
    for _ in range(180):
        if "LISTEN" in RB.ssh("cat %s/%s.out 2>/dev/null || true" % (remote, log)).stdout:
            return
        time.sleep(1)
    raise RuntimeError("server did not start")


def cmd_opt(a, server_opts):
    dep, bit_sha, hwh_sha, t = preflight(a.name)
    local, remote = new_run(a.tag)
    if any(o == "unpack=c" for o in server_opts):
        RB.ssh("cd %s && gcc -O2 -shared -fPIC -o libunpack24.so unpack24.c" % remote)
    cmd = ("python3.6 -u {run}/opt_server.py {dep}/overlay/design_1_wrapper.bit {port} {cpu} {prio} "
           "{run}/out {k} {opts}").format(run=remote, dep=dep, port=a.port, cpu=a.cpu, prio=a.fifo,
                                          k=a.vote_k, opts=" ".join(server_opts))
    b0, p0 = board_net_snapshot(), pc_net_snapshot()
    t_pc0 = time.time()
    pid = RB.launch(dep, remote, cmd, "server")
    wait_listen(remote, "server")
    ccmd = [str(CLIENT), "192.168.2.99", str(a.port), str(WINDOWS), str(N_UNIQUE), str(a.n_total),
            str(a.chunk), a.fmt, str(a.nudge_us), str(a.spin_us), a.pc_prio, str(local / "client")]
    env, gui = dict(__import__("os").environ), None
    if a.gui:
        env["RT_GUI_UDP_PORT"] = str(a.port + 100)
        gui = subprocess.Popen([sys.executable, "-m", "tools.end_to_end_rt_optimization.gui_monitor", "--port",
                                str(a.port + 100), "--out", str(local / "gui")], cwd=str(REPO))
        time.sleep(2.0)
    rc = subprocess.run(ccmd, timeout=a.n_total * 0.03 + 600, env=env).returncode
    if gui:
        gui.wait(timeout=120)
    RB.wait_pid(pid, poll=3, limit=300)
    b1, p1 = board_net_snapshot(), pc_net_snapshot()
    for f in ("out", "server.out", "server_guard.log"):
        RB.scp_from("%s/%s" % (remote, f), local)
    (local / "net_board_before.txt").write_text(b0)
    (local / "net_board_after.txt").write_text(b1)
    (local / "net_pc_before.txt").write_text(p0)
    (local / "net_pc_after.txt").write_text(p1)
    net = {"board_tcp_retrans_segs": _delta(tcp_counter(b0, "RetransSegs"), tcp_counter(b1, "RetransSegs")),
           "board_tcp_in_errs": _delta(tcp_counter(b0, "InErrs"), tcp_counter(b1, "InErrs")),
           "pc_tcp_segments_retransmitted_systemwide": _delta(pc_retrans(p0), pc_retrans(p1))}
    RB.write_meta(local, kind="opt_roundtrip", deployment=dep, bit_sha256_board=bit_sha,
                  hwh_sha256_board=hwh_sha, board_dir=remote, board_command=cmd, client_command=ccmd,
                  client_rc=rc, temp_start_c=t, pc_start_unix=t_pc0, pc_end_unix=time.time(), net=net,
                  n_unique=N_UNIQUE)
    from tools.end_to_end_rt_optimization.analyze import analyze
    rep, *_ = analyze(local, REPO / RB.REFS[a.name], a.warmup, a.vote_k)
    if a.gui:
        from tools.end_to_end_rt_optimization.host_runs import gui_e_summary
        g = gui_e_summary(local, a.warmup)
        (local / "gui_analysis.json").write_text(json.dumps(g, indent=1, default=float))
        print("GUI", json.dumps({k: g[k] for k in ("summary", "E_ready_to_render_submitted")}, default=float))
    s = rep["D_window_ready_to_result"]
    print(json.dumps({"dir": str(local), "rc": rc, "received": rep["received"], "outputs": rep["outputs"],
                      "aborted": rep["aborted"], "net": net, "latency_ms": s["latency_ms"],
                      "deadline": s["deadline"]}, indent=1, default=float), flush=True)
    return rep


def _delta(x0, x1):
    return None if x0 is None or x1 is None else x1 - x0


def cmd_baseline(a):
    """Original server + original Python client, evidence redirected to the new directory."""
    RB.OUT = OUT
    if a.gil_fix:
        sys.setswitchinterval(1e-4)          # receiver thread no longer waits for the spinning sender
    ns = argparse.Namespace(name=a.name, tag=a.tag, port=a.port, vote_k=a.vote_k, board_stall_at=-1,
                            board_stall_ms=0.0, quickack=False)
    RB.cmd_roundtrip(ns, ["--n-total", str(a.n_total), "--warmup", str(a.warmup)])
    d = sorted(OUT.glob("*_%s" % a.tag))[-1]
    meta = json.loads((d / "run_meta.json").read_text())
    meta["gil_fix_switchinterval_s"] = 1e-4 if a.gil_fix else None
    (d / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(d)


def main():
    argv = sys.argv[1:]
    server_opts = []
    if "--" in argv:
        i = argv.index("--")
        argv, server_opts = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("opt")
    b = sub.add_parser("baseline")
    for p in (o, b):
        p.add_argument("--name", default=V3)
        p.add_argument("--tag", required=True)
        p.add_argument("--n-total", type=int, default=3200)
        p.add_argument("--warmup", type=int, default=200)
        p.add_argument("--port", type=int, default=50711)
        p.add_argument("--vote-k", type=int, default=5)
    o.add_argument("--chunk", type=int, default=1024)
    o.add_argument("--fmt", choices=["i32", "p24"], default="i32")
    o.add_argument("--nudge-us", type=float, default=0)
    o.add_argument("--spin-us", default="1000/200")
    o.add_argument("--pc-prio", choices=["normal", "high", "mmcss"], default="mmcss")
    o.add_argument("--cpu", type=int, default=1)
    o.add_argument("--fifo", type=int, default=50)
    o.add_argument("--gui", action="store_true")
    b.add_argument("--gil-fix", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "opt":
        cmd_opt(a, server_opts)
    else:
        cmd_baseline(a)


if __name__ == "__main__":
    main()
