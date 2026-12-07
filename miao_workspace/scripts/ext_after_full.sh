#!/bin/bash
# Run the untested Sort cases (case 30 onward) of one difficulty, starting from the memory snapshot a
# full batch had right after its own case 29 of that difficulty. This reproduces what that batch would
# have done with a larger --num_cases for this difficulty; later difficulties do not see these cases.
#
# If the full batch is still running, wait until the difficulty is finished first (its run_<OPT-1>/
# lang_tree.pth backup appears), and give up if the batch process PID dies before that.
#
# Usage:
#   ALG=mlaq_tipfix SRC=<full batch root> OPT=3 EPOCH=mlaq_tipfix/<name> [PID=<run_benchmark pid>] bash ext_after_full.sh
set -uo pipefail
D=/path/to/MARL_RSIHarness_data
: "${ALG:?}" "${SRC:?}" "${OPT:?}" "${EPOCH:?}"
RUN=$((OPT-1))
SNAP=$SRC/run_$RUN/case_29/lang_tree.pth
echo "=== waiting for $SRC difficulty $OPT to finish $(date '+%F %T')"
while [ ! -f "$SRC/run_$RUN/lang_tree.pth" ]; do
  if [ -n "${PID:-}" ] && ! kill -0 "$PID" 2>/dev/null; then
    sleep 5; [ -f "$SRC/run_$RUN/lang_tree.pth" ] && break
    echo "ABORT: source batch process $PID exited before difficulty $OPT finished"; exit 1
  fi
  sleep 60
done
sleep 10
[ -f "$SNAP" ] || { echo "ABORT: missing $SNAP"; exit 1; }
echo "=== snapshot ready $(date '+%F %T'): $SNAP"
echo "    sha256(case_29)=$(sha256sum < "$SNAP" | cut -c1-16) sha256(run_$RUN)=$(sha256sum < "$SRC/run_$RUN/lang_tree.pth" | cut -c1-16)"
ALG=$ALG SNAP=$SNAP START_OPT=$OPT END_OPT=$OPT START_CASE=30 EPOCH=$EPOCH bash $D/scripts/run_warmstart.sh
