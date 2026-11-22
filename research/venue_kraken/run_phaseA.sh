#!/bin/zsh
# 073 Phase A CPU chain (preregistration_phaseA.json), sequential, after run_50k.sh: space-a thresholds picked on the
# Kraken training tails -> early folds of the 4 arms -> selection committed (path-limited) -> late folds -> confirm ->
# the Kraken gap screen. Frozen models, FT_MLX_DEVICE=cpu, nice. Never touches pids 2661 / 41849; never trains.
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export FT_MLX_DEVICE=cpu
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() { (cd $ROOT && PYTHONPATH=user_data/strategies nice $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$1.json --folds $2 2>&1 | grep -E "DONE|failed|zero_trade|\*\*\*"); }
while pgrep -f "venue_kraken/run_50k.sh" >/dev/null; do sleep 60; done
cd $R
echo "=== space a: pick $(date)"
PYTHONPATH=.:evaluation nice $PY -m research.venue_kraken.retune pick 2>&1 | grep -E "^f[0-9]|Error|Traceback" || die pick
[ -f research/venue_kraken/retune_a_thresholds.json ] || die "no thresholds"
E=f00,f01,f02,f03,f04,f05,f06,f07; L=f08,f09,f10,f11,f12,f13,f14
for a in rp50 v50 v30 v20; do echo "=== krk_csa_$a early $(date)"; RF krk_csa_$a $E; done
for a in rp50 v50 v30 v20; do grep -L "Using data directory: user_data/data/kraken_priced" /tmp/wf_arm_krk_csa_${a}_f0[0-7].log | grep . && die "datadir $a"; done
PYTHONPATH=.:evaluation $PY -m research.venue_kraken.retune select 2>&1 | grep -v Warn || die select
git add research/venue_kraken/retune_a_selection.json research/venue_kraken/retune_a_thresholds.json \
  evaluation/folds/plan_krk_csa_rp50.json evaluation/folds/plan_krk_csa_v50.json evaluation/folds/plan_krk_csa_v30.json evaluation/folds/plan_krk_csa_v20.json
git commit -q -m "073 A5a: space a (entry veto) early selection, committed before any late fold of the space is run

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/venue_kraken/retune_a_selection.json research/venue_kraken/retune_a_thresholds.json \
  evaluation/folds/plan_krk_csa_rp50.json evaluation/folds/plan_krk_csa_v50.json evaluation/folds/plan_krk_csa_v30.json evaluation/folds/plan_krk_csa_v20.json || die "commit selection"
for a in rp50 v50 v30 v20; do echo "=== krk_csa_$a late $(date)"; RF krk_csa_$a $L; done
PYTHONPATH=.:evaluation $PY -m research.venue_kraken.retune confirm 2>&1 | grep -v Warn || die confirm
echo "=== gap screen on Kraken $(date)"
PYTHONPATH=.:evaluation nice $PY -m research.venue_kraken.gap 2>&1 | grep -v Warn | tail -8 || die gap
echo "=== done $(date)"
