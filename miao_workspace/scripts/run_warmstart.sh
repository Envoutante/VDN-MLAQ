#!/bin/bash
# Warm-start comparison on Sort: an algorithm starts from a baseline memory snapshot and runs
# difficulties START_OPT..END_OPT with the same protocol as run_benchmark.py (tsteps 8, 30 cases per difficulty).
#
# Usage:
#   ALG=vdn_mlaq_v4 SNAP=<.../run_2/lang_tree.pth> START_OPT=4 bash run_warmstart.sh
# Optional: END_OPT (default 6), EPOCH (default ALG/<YYYYMMDD_HHMM>_gpt61sol_ws<START_OPT-1>),
#           START_CASE (resume inside START_OPT; restores the tree from the previous case snapshot),
#           NUM_CASES (cases per difficulty, default 30),
#           LLM (default gpt-6.1-sol), EFFORT (default low).
set -uo pipefail
D=/path/to/MARL_RSIHarness_data
REPO=/path/to/MARL_RSIHarness/VDN-MLAQ
PY=$D/envs/mlaq/bin/python
: "${ALG:?set ALG, e.g. vdn_mlaq_v4}" "${SNAP:?set SNAP to a baseline lang_tree.pth}" "${START_OPT:?set START_OPT}"
END_OPT=${END_OPT:-6}; START_CASE=${START_CASE:-0}; NUM_CASES=${NUM_CASES:-30}; LLM=${LLM:-gpt-6.1-sol}; EFFORT=${EFFORT:-low}
EPOCH=${EPOCH:-$ALG/$(date +%Y%m%d_%H%M)_gpt61sol_ws$((START_OPT-1))}
ROOT=$REPO/data/sort_dialog/$EPOCH
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
# Replay videos are off by default (VIDEO=1 turns them back on); they do not affect results.
NO_VIDEO=$([ "${VIDEO:-0}" = "1" ] && echo "" || echo "--no_video")
mkdir -p "$ROOT"
if [ ! -f "$ROOT/WARMSTART.txt" ]; then
  cp "$SNAP" "$ROOT/lang_tree.pth"
  SNAP_MEM="$(dirname "$SNAP")/memory.pth"; [ -f "$SNAP_MEM" ] && cp "$SNAP_MEM" "$ROOT/memory.pth"
  { echo "algorithm: $ALG"; echo "llm: $LLM (reasoning_effort=$EFFORT, temperature=1)"
    echo "snapshot: $SNAP"; echo "snapshot_sha256: $(sha256sum "$SNAP" | cut -d' ' -f1)"
    echo "memory_snapshot: $([ -f "$SNAP_MEM" ] && echo "$SNAP_MEM" || echo 'none (baseline memory empty)')"
    echo "difficulties: $START_OPT..$END_OPT"; echo "started: $(date '+%F %T')"; } > "$ROOT/WARMSTART.txt"
fi
cd "$REPO"
for opt in $(seq "$START_OPT" "$END_OPT"); do
  run=$((opt-1)); first=0; [ "$opt" -eq "$START_OPT" ] && first=$START_CASE
  if [ "$first" -gt 0 ] && [ -f "$ROOT/run_$run/case_$((first-1))/lang_tree.pth" ]; then
    cp "$ROOT/run_$run/case_$((first-1))/lang_tree.pth" "$ROOT/lang_tree.pth"
  fi
  echo "=== $ALG optimal_steps=$opt run_$run from case $first start $(date '+%F %T')"
  "$PY" -u "algorithms/$ALG/run_MLAQ.py" --task sort_dialog --llm_source "$LLM" --reasoning_effort "$EFFORT" \
     --epoch "$EPOCH" --optimal_steps "$opt" --start_run_id "$run" --start_case_id "$first" --num_cases "$NUM_CASES" \
     --tsteps 8 --num_runs 1 --skip_display $NO_VIDEO --tree_load || { echo "FAILED opt=$opt"; exit 1; }
  cp "$ROOT/lang_tree.pth" "$ROOT/run_$run/lang_tree.pth"
  [ -f "$ROOT/memory.pth" ] && cp "$ROOT/memory.pth" "$ROOT/run_$run/memory.pth"
  echo "=== $ALG optimal_steps=$opt done $(date '+%F %T')"
done
echo "finished: $(date '+%F %T')" >> "$ROOT/WARMSTART.txt"
