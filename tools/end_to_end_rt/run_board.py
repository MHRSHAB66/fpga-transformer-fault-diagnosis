"""Orchestrate non-destructive physical experiments on the Z-Turn (research tool).

Only existing deployments are used (/home/xilinx/deployments/<name>); nothing is flashed,
installed or reconfigured. Each run gets a NEW board directory /home/xilinx/e2ert_<tag>
holding copies of the research scripts and the existing temperature guard (75 C), and a
NEW local evidence directory with run_meta.json (deployment, bitstream SHA-256 read on
the board, command, git HEAD, PC times).

  python -m tools.end_to_end_rt.run_board stage --name seq256_vote_z7020_20261110 --tag v3_stage30k
  python -m tools.end_to_end_rt.run_board roundtrip --name seq256_vote_z7020_20261110 --tag rt_p30k \
      -- --n-total 30000 --mode periodic
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOST = "root@192.168.2.99"
KEY = str(Path.home() / ".ssh" / "id_zturn")
DEPLOY = "/home/xilinx/deployments"
RAW_GZ = "/home/xilinx/raw_testset_20261109/fpga_testset_raw.i32.gz"
OUT = REPO / "artifacts" / "experiments" / "end_to_end_rt" / "physical"
PC_RAW = REPO / "artifacts" / "results" / "fpga_rawinput_testset_20261109" / "fpga_testset_raw.i32.gz"
REFS = {"seq256_vote_z7020_20261110":
        "artifacts/results/onchip_preprocess_20261109/csim_raw_argmax/csim_logits.txt",
        "seq256_raw_argmax_z7020_20261109":
        "artifacts/results/onchip_preprocess_20261109/csim_raw_argmax/csim_logits.txt",
        "seq256_vote_noiseaug_z7020_20261111":
        "artifacts/results/noiseaug_int10_20261111/csim_raw_argmax/csim_logits.txt"}
SSH = ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST]


def ssh(cmd, check=True, timeout=120):
    r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError("ssh failed (%d): %s\n%s" % (r.returncode, cmd, r.stderr))
    return r


def scp_to(local, remote):
    subprocess.run(["scp", "-q", "-i", KEY, str(local), "%s:%s" % (HOST, remote)], check=True)


def scp_from(remote, local):
    subprocess.run(["scp", "-q", "-r", "-i", KEY, "%s:%s" % (HOST, remote), str(local)], check=True)


def preflight(name):
    busy = ssh("pgrep -af 'fpga_|rt_stage_runner|e2e_rt_server' | grep -v pgrep || true").stdout.strip()
    if busy:
        raise RuntimeError("board busy:\n" + busy)
    dep = "%s/%s" % (DEPLOY, name)
    sha = ssh("sha256sum %s/overlay/design_1_wrapper.bit %s/overlay/design_1_wrapper.hwh"
              % (dep, dep)).stdout.split()
    temp = ssh("cat /sys/bus/iio/devices/iio:device0/in_temp0_raw /sys/bus/iio/devices/iio:device0/"
               "in_temp0_offset /sys/bus/iio/devices/iio:device0/in_temp0_scale").stdout.split()
    t = (float(temp[0]) + float(temp[1])) * float(temp[2]) / 1000
    if t >= 65:
        raise RuntimeError("board too warm to start: %.1f C" % t)
    return dep, sha[0], sha[2], t


def new_run(tag, name, cmd):
    local = OUT / ("%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), tag))
    local.mkdir(parents=True, exist_ok=False)
    remote = "/home/xilinx/e2ert_%s_%s" % (tag, time.strftime("%Y%m%d_%H%M%S"))
    ssh("mkdir %s" % remote)
    for f in ("tools/end_to_end_rt/board/rt_stage_runner.py", "tools/end_to_end_rt/board/e2e_rt_server.py",
              "tools/board/temp_guard.sh"):
        scp_to(REPO / f, remote + "/")
    ssh("chmod +x %s/*.py %s/temp_guard.sh" % (remote, remote))
    return local, remote


def launch(dep, remote, cmd, log):
    body = ("cd {dep}/driver; PYTHONPATH={dep}/driver:{run} nohup {cmd} > {run}/{log}.out 2>&1 "
            "< /dev/null & pid=$!; nohup {run}/temp_guard.sh $pid {run}/{log}_guard.log 75 1 "
            "> /dev/null 2>&1 < /dev/null & echo $pid").format(dep=dep, run=remote, cmd=cmd, log=log)
    return ssh(body).stdout.strip()


def wait_pid(pid, poll=20, limit=None):
    t0 = time.time()
    while ssh("kill -0 %s 2>/dev/null && echo RUN || echo END" % pid).stdout.strip() == "RUN":
        if limit and time.time() - t0 > limit:
            raise TimeoutError("board process still running")
        time.sleep(poll)


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                          text=True).stdout.strip()


def write_meta(local, **kw):
    (local / "run_meta.json").write_text(json.dumps({"git_head": git_head(), **kw}, indent=1))


def cmd_stage(a):
    dep, bit_sha, hwh_sha, t = preflight(a.name)
    local, remote = new_run(a.tag, a.name, None)
    cmd = ("python3.6 -u {run}/rt_stage_runner.py {dep}/overlay/design_1_wrapper.bit {gz} 4096 {n} "
           "{w} 1 50 {run}/out {k} {ml} {gc}").format(run=remote, dep=dep, gz=RAW_GZ, n=a.n_total,
                                                       w=a.warmup, k=a.vote_k, ml=int(a.mlock),
                                                       gc=int(a.gcoff))
    t_pc0 = time.time()
    pid = launch(dep, remote, cmd, "stage")
    print("board pid", pid, remote, flush=True)
    wait_pid(pid, poll=30)
    for f in ("out", "stage.out", "stage_guard.log"):
        scp_from("%s/%s" % (remote, f), local)
    write_meta(local, kind="board_stage", deployment=dep, bit_sha256_board=bit_sha,
               hwh_sha256_board=hwh_sha, board_dir=remote, command=cmd, temp_start_c=t,
               pc_start_unix=t_pc0, pc_end_unix=time.time())
    print((local / "stage.out").read_text()[-1500:])


def cmd_roundtrip(a, client_args):
    from tools.end_to_end_rt import pc_client
    dep, bit_sha, hwh_sha, t = preflight(a.name)
    local, remote = new_run(a.tag, a.name, None)
    cmd = (("E2E_QUICKACK=1 " if a.quickack else "") +
           "python3.6 -u {run}/e2e_rt_server.py {dep}/overlay/design_1_wrapper.bit {port} 1 50 0 40 "
           "{run}/out {k} {ss} {sm}").format(run=remote, dep=dep, port=a.port, k=a.vote_k,
                                             ss=a.board_stall_at, sm=a.board_stall_ms)
    t_pc0 = time.time()
    pid = launch(dep, remote, cmd, "server")
    for _ in range(120):
        if "LISTEN" in ssh("cat %s/server.out 2>/dev/null || true" % remote).stdout:
            break
        time.sleep(1)
    else:
        raise RuntimeError("server did not start")
    cfg = pc_client.parser().parse_args(
        ["--raw", str(PC_RAW), "--reference", str(REPO / REFS[a.name]), "--port", str(a.port),
         "--vote-k", str(a.vote_k), "--out", str(local / "pc")] + client_args)
    summ = pc_client.run(cfg)
    wait_pid(pid, poll=5, limit=600)
    for f in ("out", "server.out", "server_guard.log"):
        scp_from("%s/%s" % (remote, f), local)
    write_meta(local, kind="pc_board_pc_roundtrip", deployment=dep, bit_sha256_board=bit_sha,
               hwh_sha256_board=hwh_sha, bit_sha256_server_reported=summ["board_bit_sha256"],
               board_dir=remote, board_command=cmd, client_args=client_args, temp_start_c=t,
               pc_start_unix=t_pc0, pc_end_unix=time.time(),
               board_stall=[a.board_stall_at, a.board_stall_ms])


def main():
    argv = sys.argv[1:]
    client_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, client_args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--name", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--n-total", type=int, default=30200)
    s.add_argument("--warmup", type=int, default=200)
    s.add_argument("--vote-k", type=int, default=5)
    s.add_argument("--mlock", action="store_true")
    s.add_argument("--gcoff", action="store_true")
    r = sub.add_parser("roundtrip")
    r.add_argument("--name", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--port", type=int, default=50601)
    r.add_argument("--vote-k", type=int, default=5)
    r.add_argument("--board-stall-at", type=int, default=-1)
    r.add_argument("--board-stall-ms", type=float, default=0.0)
    r.add_argument("--quickack", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        cmd_stage(a)
    else:
        cmd_roundtrip(a, client_args)


if __name__ == "__main__":
    main()
