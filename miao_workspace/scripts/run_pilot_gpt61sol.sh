#!/bin/bash
# Pilot reproduction of the project MLAQ baseline with gpt-6.1-sol (reasoning effort low, temperature 1).
# Same protocol as run_benchmark.py, but only the first N cases of difficulties 1..MAX_OPT.
set -uo pipefail
D=/path/to/MARL_RSIHarness_data
REPO=/path/to/MARL_RSIHarness/VDN-MLAQ
PY=$D/envs/mlaq/bin/python
EPOCH=${EPOCH:-mlaq/20261124_gpt61sol_pilot}
N=${N:-5}; MAX_OPT=${MAX_OPT:-2}
ROOT=$REPO/data/sort_dialog/$EPOCH
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
# Replay videos are off by default (VIDEO=1 turns them back on); they do not affect results.
NO_VIDEO=$([ "${VIDEO:-0}" = "1" ] && echo "" || echo "--no_video")
cd "$REPO"
for opt in $(seq 1 $MAX_OPT); do
  run=$((opt-1)); extra=""; [ $opt -gt 1 ] && extra="--tree_load"
  echo "=== optimal_steps=$opt run_$run cases 0..$((N-1)) start $(date '+%F %T')"
  "$PY" -u algorithms/mlaq/run_MLAQ.py --task sort_dialog --llm_source gpt-6.1-sol --reasoning_effort low \
     --epoch "$EPOCH" --optimal_steps $opt --start_run_id $run --start_case_id 0 --num_cases $N \
     --tsteps 8 --num_runs 1 --skip_display $NO_VIDEO $extra || { echo "FAILED opt=$opt"; exit 1; }
  [ -f "$ROOT/lang_tree.pth" ] && cp "$ROOT/lang_tree.pth" "$ROOT/run_$run/lang_tree.pth"
  echo "=== optimal_steps=$opt done $(date '+%F %T')"
done
