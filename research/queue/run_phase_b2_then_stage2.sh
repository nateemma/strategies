#!/bin/zsh
# 073 Phase B, rest of B2 (preregistration_phaseB.json), then 070 stage 2 (user 2026-11-30: "option 1, queue Phase B
# before stage 2"). Replaces research/queue/run_stage2_after_071.sh (that waiter was stopped). The original Phase B chain
# (venue_kraken/run_phase_b.sh) stopped 2026-11-29 at "eval early g03"; g03's early eval was re-run by hand 2026-11-30
# (8/8 folds), so this resumes at g04 training, with the same steps and order as run_phase_b.sh.
# Waits until no flh matrix / run_folds runs (3 idle checks 60 s apart), runs B2, then execs the unchanged stage 2 chain
# -- also when a B2 step fails, so a B2 failure never strands stage 2 (the failure is logged; b2select runs only if
# both early evals finished; late folds are read only after the selection is committed).
# run_folds output goes in full to /tmp/phase_b2_<step>.log; rc is run_folds' own (not grep's). Patterns bracketed.
# Lives outside research/flh/. One GPU job at a time; never touches the live bots / recorders.
#   nohup zsh research/queue/run_phase_b2_then_stage2.sh >> research/venue_kraken/run_phase_b.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
unset FT_MLX_DEVICE
RF() {  # $1 run id, $2 folds (optional), $3 log tag
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json ${2:+--folds $2} > /tmp/phase_b2_$3.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|training on|\*\*\*" /tmp/phase_b2_$3.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail of /tmp/phase_b2_$3.log:"; tail -20 /tmp/phase_b2_$3.log; }
  return $rc
}
reset_eval() { rm -f $R/regime/arms/$1_f*_F*.json $R/evaluation/folds/results_$1_seed1.json; }
check_train() { for f in /tmp/wf_train_$1_f*.log; do grep -q "Using data directory: user_data/data/kraken_priced" $f || { echo "   $f did not read Kraken data"; return 1; }; done; }
PICK() { (cd $R && PYTHONPATH=.:evaluation $PY -c "
import sys; sys.path[:0]=['.','evaluation','NNNC']
from pathlib import Path
from research.venue_kraken.retune import pick_for
pick_for('$1', {t: 0.5 for t in '$2'.split(',')}, Path('research/venue_kraken/native_thresholds_$1.json'))" 2>&1 | grep -E "^f[0-9]|Error|Traceback"); }
commit() { local msg=$1; shift; (cd $R && git add -- "$@" && git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@"); }

b2() {
  local E=f00,f01,f02,f03,f04,f05,f06,f07 L=f08,f09,f10,f11,f12,f13,f14
  echo "=== B2 train kn_cs_aro_g04 $(date)"
  RF kn_cs_aro_g04 "" train_g04 || { echo "*** train g04"; return 1; }
  check_train NNNC_CS_ARO_KN_G04 || { echo "*** check_train g04"; return 1; }
  PICK kn_cs_aro_g04 kn_cs_aro_g04 || { echo "*** pick g04"; return 1; }
  reset_eval kn_cs_aro_g04
  echo "=== B2 eval early g04 $(date)"
  RF kn_cs_aro_g04 $E early_g04 || { echo "*** eval early g04"; return 1; }
  (cd $R && PYTHONPATH=.:evaluation $PY -m research.venue_kraken.native b2select 2>&1 | grep -v Warn; exit ${pipestatus[1]}) || { echo "*** b2select"; return 1; }
  commit "073 B2: label-threshold early selection, committed before the late folds are evaluated" \
    research/venue_kraken/native_b2_selection.json evaluation/folds/plan_kn_cs_aro_g03.json evaluation/folds/plan_kn_cs_aro_g04.json \
    research/venue_kraken/native_thresholds_kn_cs_aro_g03.json research/venue_kraken/native_thresholds_kn_cs_aro_g04.json \
    || { echo "*** commit b2select"; return 1; }
  for g in g03 g04; do echo "=== B2 eval late $g $(date)"; RF kn_cs_aro_$g $L late_$g || { echo "*** eval late $g"; return 1; }; done
  (cd $R && PYTHONPATH=.:evaluation $PY -m research.venue_kraken.native b2confirm 2>&1 | grep -v Warn; exit ${pipestatus[1]}) || { echo "*** b2confirm"; return 1; }
  commit "073 B2: label-threshold late confirmation" research/venue_kraken/native_b2_verdict.json || { echo "*** commit b2confirm"; return 1; }
}

echo "=== B2 rest (g04 on), then 070 stage 2: waiting for m1 $(date)"
quiet=0
while [ $quiet -lt 3 ]; do
  if pgrep -f "research[.]flh|run_folds[.]py" >/dev/null; then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 60
done
cd $R
if [ -f research/venue_kraken/native_b2_verdict.json ]; then echo "=== B2 already done $(date)"
elif b2; then echo "=== B2 done $(date)"
else echo "*** B2 stopped (see above); handing over to 070 stage 2 anyway $(date)"; fi
echo "=== starting 070 stage 2 chain $(date)" | tee -a research/pair_universe/run_stage2.log
exec zsh research/pair_universe/run_stage2_after_m1.sh >> research/pair_universe/run_stage2.log 2>&1
