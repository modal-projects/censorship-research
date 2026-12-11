#!/bin/bash
# Stops the web-search labeling step of round $1 when it starts (no per-answer
# web-search labels from round 3 on). Matches only modal processes with that round's search step.
R=$1
for i in $(seq 1 1440); do
  for pid in $(pgrep -f "modal run"); do
    cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)
    case "$cmd" in
      *"--name dsv2-$R-train"*"--step search"*) kill $pid; echo "stopped $R search step (pid $pid) at $(date -u +%H:%M:%S)"; exit 0;;
    esac
  done
  sleep 5
done
echo "no search step seen"
