#!/bin/bash
# Stops every local process of dsv2 round $1 (exactly that round, not a suffixed restart):
# its driver script and its modal runs. Their ephemeral apps stop with them.
R=$1
for pid in $(pgrep -f "round_start.sh $R " ; pgrep -f "modal run"); do
  cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)
  case "$cmd" in
    *"round_start.sh $R "*|*"--name dsv2-r$R-train "*|*"--name dsv2-r$R "*|*"--run dsv2-r$R-safety "*) kill $pid && echo "stopped $pid: ${cmd:0:120}";;
  esac
done
