#!/bin/zsh
# 073 Phase A spaces b (take-profit 0.03 / 0.04 vs current 0.022) then c (maker entry k 5 / 10 bp vs k 0), frozen
# models on Kraken candles (preregistration_phaseA.json A5 + amendment 1; research/venue_kraken/retune_bc.py). Per space:
# early folds -> selection committed (path-limited) -> late folds -> confirm. Space c's plans are derived only after
# space b's verdict (its take-profit = b's locked value). CPU (FT_MLX_DEVICE=cpu), nice, never trains, never touches
# the live bots or the depth recorders.
#   nohup zsh research/venue_kraken/run_phaseA_bc.sh >> research/venue_kraken/run_phaseA_bc.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export FT_MLX_DEVICE=cpu
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() { (cd $ROOT && PYTHONPATH=user_data/strategies nice $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$1.json --folds $2 2>&1 | grep -E "DONE|failed|zero_trade|\*\*\*"); }
M() { PYTHONPATH=.:evaluation $PY -m research.venue_kraken.retune_bc "$@" 2>&1 | grep -v Warn; return ${pipestatus[1]}; }
DD() { for a in "$@"; do grep -L "Using data directory: user_data/data/kraken_priced" /tmp/wf_arm_krk_${a}_f*.log | grep . && die "datadir $a"; done; }
COMMIT() { git add -- "$@" && git commit -q -m "073 A5$SP: space $SP early selection, committed before any late fold of the space is run

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@" || die "commit $SP"; }
cd $R
E=f00,f01,f02,f03,f04,f05,f06,f07; L=f08,f09,f10,f11,f12,f13,f14

SP=b
if [ ! -f research/venue_kraken/retune_b_verdict.json ]; then   # resumable: space b is done once its verdict exists
for a in tp30 tp40; do echo "=== krk_$a early $(date)"; RF krk_$a $E; done
DD tp30 tp40
M select_b || die select_b
COMMIT research/venue_kraken/retune_b_selection.json
for a in tp30 tp40; do echo "=== krk_$a late $(date)"; RF krk_$a $L; done
DD tp30 tp40
M confirm_b || die confirm_b
fi

SP=c
M plans_c || die plans_c
for a in mk5 mk10; do echo "=== krk_$a early $(date)"; RF krk_$a $E; done
DD mk5 mk10
M select_c || die select_c
COMMIT research/venue_kraken/retune_c_selection.json research/venue_kraken/retune_b_verdict.json \
  research/venue_kraken/params_mk5.json research/venue_kraken/params_mk10.json \
  evaluation/folds/plan_krk_mk5.json evaluation/folds/plan_krk_mk10.json
for a in mk5 mk10; do echo "=== krk_$a late $(date)"; RF krk_$a $L; done
DD mk5 mk10
M confirm_c || die confirm_c
echo "=== done $(date)"
