#!/usr/bin/env bash
# usage: kaggle/sp03f/wait.sh <kernel-slug> [...]   -- returns when every kernel is complete/error
while true; do
  all=1
  for k in "$@"; do
    s=$(kaggle kernels status "mehrdadsheikhabbasi/$k" 2>/dev/null | grep -oiE 'complete|error|running|queued|cancel[a-z]*' | head -1)
    echo "$(date +%H:%M) $k ${s:-unknown}"
    case "$s" in complete|COMPLETE|error|ERROR|cancel*|CANCEL*) ;; *) all=0;; esac
  done
  [ $all = 1 ] && break
  sleep 120
done
