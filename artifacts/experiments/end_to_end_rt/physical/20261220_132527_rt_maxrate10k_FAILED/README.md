# rt_maxrate10k: FAILED (communication outage), 2026-12-20

- Experiment: PC -> board -> PC at maximum rate (2 windows in flight, 32 KiB each), V3 vote overlay.
- Started 13:25:21 PC time. About 96 s after the overlay load (board uptime 4,510 s -> 4,606 s), the
  Zynq GEM driver (macb) logged "wait for end of transfer timed out", then "link down" at 4,677 s.
  The PC TCP stack aborted the connection (WinError 10053). The board kept running (serial console
  alive), but eth0 stayed NO-CARRIER with no automatic recovery.
- The PC client then hung (receiver thread died on ConnectionAbortedError; fixed afterwards in
  pc_client.py: errors are now recorded and the run ends as ABORTED). The process was stopped at ~14:19.
- No timing data from this run are reported. Board-side out/ could not be fetched (network down).
- Consequence for the audit: the Ethernet path is not only unbounded in latency but can fail
  permanently under sustained load (demonstrated violation; availability, not just timing).
- Recovery requires an operator action on the board (cable replug, power cycle, or `ip link` reset,
  which is a privileged network change and was NOT performed).
