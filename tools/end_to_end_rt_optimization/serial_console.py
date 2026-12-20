"""Run shell commands on the board over its USB-UART console (COM6, 115200) and capture output.

Used only for diagnostics when the Ethernet management link is down. Commands are sent to an
already logged-in shell; nothing here logs in or elevates.

    python -m tools.end_to_end_rt_optimization.serial_console "uptime" "ip link show eth0"
"""
from __future__ import annotations

import argparse
import time

import serial


def run(cmds, port="COM6", baud=115200, settle_s=1.5, max_wait_s=20.0):
    out = []
    with serial.Serial(port, baud, timeout=0.2) as s:
        s.reset_input_buffer()
        s.write(b"\r")
        time.sleep(0.5)
        s.read(65536)
        for c in cmds:
            marker = "__END_%d__" % int(time.time() * 1000)
            s.write((c + "; echo " + marker + "\r").encode())
            buf, t0 = b"", time.time()
            while time.time() - t0 < max_wait_s:
                buf += s.read(65536)
                if buf.count(marker.encode()) >= 2:      # echoed command line + printed marker
                    break
            time.sleep(0.05)
            out.append((c, buf.decode(errors="replace")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmds", nargs="+")
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--max-wait-s", type=float, default=20.0)
    a = ap.parse_args()
    for c, o in run(a.cmds, a.port, max_wait_s=a.max_wait_s):
        print("=== %s\n%s" % (c, o))


if __name__ == "__main__":
    main()
