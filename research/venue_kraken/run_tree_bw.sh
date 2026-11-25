#!/bin/zsh
# 073 B1-T amendment 1 (preregistration_tree.json): arm 2 and its comparator re-run with a 10M wallet (stake unchanged),
# CPU only, beside the GPU queue. Never touches the live bots or the depth recorders.
#   nohup zsh research/venue_kraken/run_tree_bw.sh >> research/venue_kraken/run_tree_bw.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation FT_MLX_DEVICE=cpu
cd $R
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
T() { $PY -m research.venue_kraken.tree "$@" 2>&1 | grep -E "^krk_|REFUSED|Error|Traceback|PASS|FAIL|INCONCL"; return ${pipestatus[1]}; }
RF() { (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$1.json 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*"); }
for t in krk_cs_tree_bw krk_cs_aro_bw; do
  echo "=== B1-T amendment 1 backtest $t $(date)"
  RF $t || die "backtest $t"
done
T check --bw || die "instrument check failed (no P&L read; see tree_instrument_bw.json)"
T verdict --bw || die verdict
git add research/venue_kraken/tree_instrument_bw.json research/venue_kraken/verdict_tree_bw.json && git commit -q -m "073 B1-T amendment 1: arm 2 10M-wallet instrument check and verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/venue_kraken/tree_instrument_bw.json research/venue_kraken/verdict_tree_bw.json
echo "=== done $(date)"; sysctl vm.swapusage
