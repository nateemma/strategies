#!/bin/zsh
# 073 Phase B GPU queue (preregistration_phaseB.json). Starts ONLY after the m1 matrix, the 069 / 068 / 071 chains and
# the 073 Phase A CPU chain have all exited and no run_folds is alive (3 consecutive idle checks, 10 min apart).
# B1 moved up the queue (user 2026-11-24): queue/run_phase_b1_after_stage2.sh runs it after 070 stage 2; it is skipped
# here once verdict_native.json exists. One GPU job at a time; never touches pids 2661 / 41849. B3 / B4 are added once Phase A's confirmations are known.
#   nohup research/venue_kraken/run_phase_b.sh > research/venue_kraken/run_phase_b.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
unset FT_MLX_DEVICE
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
busy() {
  pgrep -f "research.flh" >/dev/null || pgrep -f "model_type/run_after_m1.sh" >/dev/null \
  || pgrep -f "pair_universe/run_stage2_after_m1.sh" >/dev/null || pgrep -f "queue/run_phase_b1_after_stage2.sh" >/dev/null \
  || pgrep -f "wsizer/run_068_after_m1.sh" >/dev/null || pgrep -f "venue_price/run_after_m1.sh" >/dev/null \
  || pgrep -f "venue_kraken/run_phaseA.sh" >/dev/null || pgrep -f "venue_kraken/run_50k.sh" >/dev/null \
  || pgrep -f "run_folds.py" >/dev/null
}
RF() { (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$1.json ${2:+--folds} ${2:+$2} 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*"); }
reset_eval() { rm -f $R/regime/arms/$1_f*_F*.json $R/evaluation/folds/results_$1_seed1.json; }
check_train() { for f in /tmp/wf_train_$1_f*.log; do grep -q "Using data directory: user_data/data/kraken_priced" $f || die "training of $f did not read Kraken data"; done; }
PICK() { (cd $R && PYTHONPATH=.:evaluation $PY -c "
import sys; sys.path[:0]=['.','evaluation','NNNC']
from pathlib import Path
from research.venue_kraken.retune import pick_for
pick_for('$1', {t: 0.5 for t in '$2'.split(',')}, Path('research/venue_kraken/native_thresholds_$1.json'))" 2>&1 | grep -E "^f[0-9]|Error|Traceback"); }
commit() { local msg=$1; shift; (cd $R && git add "$@" && git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@") || die "commit: $msg"; }

echo "=== waiting for m1, 069, 068, 071 and 073 Phase A $(date)"
quiet=0
while true; do
  if busy; then quiet=0; else quiet=$((quiet + 1)); echo "   idle check $quiet $(date)"; [ $quiet -ge 3 ] && break; fi
  sleep 600
done

if [ -f $R/research/venue_kraken/verdict_native.json ]; then echo "=== B1 already done (queue/run_phase_b1_after_stage2.sh) $(date)"; else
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
fi

E=f00,f01,f02,f03,f04,f05,f06,f07; L=f08,f09,f10,f11,f12,f13,f14
for g in g03 g04; do
  echo "=== B2 train kn_cs_aro_$g $(date)"
  RF kn_cs_aro_$g || die "train $g"
  check_train NNNC_CS_ARO_KN_${(U)g}
  PICK kn_cs_aro_$g kn_cs_aro_$g || die "pick $g"
  reset_eval kn_cs_aro_$g
  RF kn_cs_aro_$g $E || die "eval early $g"
done
(cd $R && PYTHONPATH=.:evaluation $PY -m research.venue_kraken.native b2select 2>&1 | grep -v Warn) || die b2select
commit "073 B2: label-threshold early selection, committed before the late folds are evaluated" research/venue_kraken/native_b2_selection.json \
  evaluation/folds/plan_kn_cs_aro_g03.json evaluation/folds/plan_kn_cs_aro_g04.json
for g in g03 g04; do RF kn_cs_aro_$g $L || die "eval late $g"; done
(cd $R && PYTHONPATH=.:evaluation $PY -m research.venue_kraken.native b2confirm 2>&1 | grep -v Warn) || die b2confirm
commit "073 B2: label-threshold late confirmation" research/venue_kraken/native_b2_verdict.json
echo "=== B1-B2 done; B3/B4 to be appended after Phase A confirmations $(date)"
