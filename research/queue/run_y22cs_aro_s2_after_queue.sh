#!/bin/zsh
# cs_aro 2022 stress test, seed 2 (research/bear2022/preregistration_cs_aro_s2.json; descriptive). GPU training, so it
# runs LAST: waits until m1, 074 (run_074_after_m1), 073 B2 + 070 stage 2, m1c and the stacking screen have all exited
# and no research.flh / run_folds process is alive (3 idle checks 10 min apart). Then: train Y22ARO seed 2
# (run_folds plan_y22aro --seed 2), pick + verify the one agree threshold, copy it to plan_y22cs_aro_r2, run it with
# --seed 2, instrument check (no P&L read on failure), report, commit. Patterns bracketed; lives outside research/flh/.
#   nohup zsh research/queue/run_y22cs_aro_s2_after_queue.sh >> research/bear2022/cs_aro_s2.log 2>&1 &
R=${0:A:h:h:h}
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
unset FT_MLX_DEVICE
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 plan file, $2 log tag
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/$1 --seed 2 > /tmp/y22cs_s2_$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|training on|\*\*\*" /tmp/y22cs_s2_$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail of /tmp/y22cs_s2_$2.log:"; tail -20 /tmp/y22cs_s2_$2.log; }
  return $rc
}
cd $R
echo "=== cs_aro 2022 seed 2: waiting for the whole queue $(date)"
quiet=0
while [ $quiet -lt 3 ]; do
  if pgrep -f "run_074_after_m1[.]sh|run_phase_b2_then_stage2[.]sh|run_stage2_after_m1[.]sh|run_m1c_after_stage2[.]sh|run_stack_nets_after_queue[.]sh|research[.]flh|run_folds[.]py" >/dev/null
  then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 600
done
echo "=== queue done; train Y22ARO seed 2 $(date)"; sysctl vm.swapusage
RF plan_y22aro.json train || die "train / ARO-standalone seed 2"
echo "=== pick $(date)"
export PYTHONPATH=.:evaluation
$PY -m research.control_sizer.pick --plan plan_y22cs_aro_s2pick.json --fold f00 --seed 2 || die "pick"
$PY -m research.control_sizer.pick --plan plan_y22cs_aro_s2pick.json --fold f00 --seed 2 --verify || die "pick verify"
$PY -c '
import json
F = "evaluation/folds/"
p = json.load(open(F + "plan_y22cs_aro_s2pick.json"))
t, x = p["thresholds"]["f00"], dict(p["threshold_picks"]["f00"])
x["source"] = "research/control_sizer/pick.py on plan_y22cs_aro_s2pick.json --seed 2 (one model for all four quarters)"
r = json.load(open(F + "plan_y22cs_aro_r2.json"))
r["thresholds"] = {f["fold_id"]: t for f in r["folds"]}
r["threshold_picks"] = {f["fold_id"]: x for f in r["folds"]}
open(F + "plan_y22cs_aro_r2.json", "w").write(json.dumps(r, indent=1) + "\n")
print("   threshold", t, "copied to", list(r["thresholds"]))
' || die "copy threshold"
echo "=== run y22cs_aro seed 2 $(date)"
unset PYTHONPATH
RF plan_y22cs_aro_r2.json run || die "y22cs_aro seed 2 run"
export PYTHONPATH=.:evaluation
$PY -m research.bear2022.cs_aro_s2 check || die "instrument failed -- INCONCLUSIVE, no P&L read (see research/bear2022/cs_aro_s2_check.json)"
$PY -m research.bear2022.cs_aro_s2 report || die "report"
O=(research/bear2022/cs_aro_s2_check.json research/bear2022/cs_aro_s2_result.json
   evaluation/folds/plan_y22cs_aro_s2pick.json evaluation/folds/plan_y22cs_aro_r2.json)
for f in evaluation/folds/results_y22_y22aro_seed2.json evaluation/folds/results_y22cs_aro_r2_seed2.json; do
  [ -f $f ] && O+=($f)
done
git add -- $O && git commit -q -m "bear2022: cs_aro 2022 stress test seed 2 (descriptive) -- result

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
