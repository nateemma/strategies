#!/bin/zsh
# 074 head fusion (research/head_fusion/preregistration.json), last fold: mt2d f14 capture + fit, then judge + commit,
# by re-running research/head_fusion/run.sh (skips passed captures). The 2026-12-01 run had mt2d f14 OOM-killed (rc=137)
# beside m1; user chose "wait for m1". Waits for the m1 matrix to exit, then runs 074 in the gap BEFORE 073 B2 / m1c:
# a holder process named "hold_research.flh_074" matches their `pgrep -f research[.]flh` waits, so they keep waiting
# until 074 is done (holder killed on exit, also on failure). Lives outside research/flh/.
#   nohup zsh research/queue/run_074_after_m1.sh >> research/head_fusion/run.log 2>&1 &
R=${0:A:h:h:h}
cd $R
(exec -a "hold_research.flh_074" sleep 1000000) &
HOLD=$!
trap 'kill $HOLD 2>/dev/null' EXIT
echo "=== 074 last fold: waiting for m1 (holder pid $HOLD) $(date)"
while pgrep -f "research[.]flh matrix" > /dev/null; do sleep 30; done
echo "=== m1 done; 074 head fusion $(date)"; sysctl vm.swapusage
zsh research/head_fusion/run.sh || echo "*** 074 run.sh rc=$? $(date)"
echo "=== releasing the queue $(date)"; sysctl vm.swapusage
