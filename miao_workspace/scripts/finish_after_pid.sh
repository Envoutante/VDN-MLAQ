#!/bin/bash
# Wait for a run_MLAQ.py process, then back up the difficulty snapshot like run_warmstart.sh would.
# Usage: finish_after_pid.sh <pid> <batch_root> <run_index>
PID=$1; ROOT=$2; RUN=$3
while kill -0 "$PID" 2>/dev/null; do sleep 30; done
cp "$ROOT/lang_tree.pth" "$ROOT/run_$RUN/lang_tree.pth"
[ -f "$ROOT/memory.pth" ] && cp "$ROOT/memory.pth" "$ROOT/run_$RUN/memory.pth"
echo "finished: $(date '+%F %T')" >> "$ROOT/WARMSTART.txt"
