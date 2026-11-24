#!/bin/zsh
# 073 Phase B step B1 only (preregistration_phaseB.json), moved up the GPU queue (user 2026-11-24): runs after the 070
# stage-2 chain exits and before 069 (069's wrapper waits for this script). B2 stays in venue_kraken/run_phase_b.sh,
# which skips B1 once verdict_native.json exists. One GPU job at a time; never touches the live bots / recorders.
#   nohup zsh research/queue/run_phase_b1_after_stage2.sh >> research/venue_kraken/run_phase_b.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
unset FT_MLX_DEVICE
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() { (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$1.json ${2:+--folds $2} 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*"); }
reset_eval() { rm -f $R/regime/arms/$1_f*_F*.json $R/evaluation/folds/results_$1_seed1.json; }
check_train() { for f in /tmp/wf_train_$1_f*.log; do grep -q "Using data directory: user_data/data/kraken_priced" $f || die "training of $f did not read Kraken data"; done; }
PICK() { (cd $R && PYTHONPATH=.:evaluation $PY -c "
import sys; sys.path[:0]=['.','evaluation','NNNC']
from pathlib import Path
from research.venue_kraken.retune import pick_for
pick_for('$1', {t: 0.5 for t in '$2'.split(',')}, Path('research/venue_kraken/native_thresholds_$1.json'))" 2>&1 | grep -E "^f[0-9]|Error|Traceback"); }
commit() { local msg=$1; shift; (cd $R && git add "$@" && git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@") || die "commit: $msg"; }

[ -f $R/research/venue_kraken/verdict_native.json ] && { echo "=== B1 already done $(date)"; exit 0; }
echo "=== B1 waiting for 070 stage 2 $(date)"
quiet=0
while true; do
  if pgrep -f "pair_universe/run_stage2_after_m1.sh" >/dev/null || pgrep -f "research[.]flh" >/dev/null \
     || pgrep -f "run_folds.py" >/dev/null; then quiet=0
  else quiet=$((quiet + 1)); echo "   idle check $quiet $(date)"; [ $quiet -ge 3 ] && break; fi
  sleep 600
done

echo "=== B1 train native cs_aro on Kraken $(date)"
RF kn_cs_aro || die "train kn_cs_aro"
check_train NNNC_CS_ARO_KN
PICK kn_cs_aro kn_cs_aro,kn_cs_aro_all3k || die "pick native"
reset_eval kn_cs_aro
RF kn_cs_aro || die "eval kn_cs_aro"
RF kn_cs_aro_all3k || die "eval kn_cs_aro_all3k"
(cd $R && PYTHONPATH=.:evaluation $PY -m research.venue_kraken.native b1 2>&1 | grep -v Warn) || die b1
commit "073 B1: native Kraken cs_aro / all3k readings" research/venue_kraken/verdict_native.json research/venue_kraken/native_thresholds_kn_cs_aro.json \
  evaluation/folds/plan_kn_cs_aro.json evaluation/folds/plan_kn_cs_aro_all3k.json
echo "=== B1 done $(date)"
