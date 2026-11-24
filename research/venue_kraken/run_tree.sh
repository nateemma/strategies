#!/bin/zsh
# 073 B1-T (preregistration_tree.json): Kraken-native tree, both arms, CPU only (FT_MLX_DEVICE=cpu), one fold per
# process, runs beside the GPU queue. Resumable: picks already in tree_picks.json are skipped. Never touches the live
# bots or the depth recorders.
#   nohup zsh research/venue_kraken/run_tree.sh >> research/venue_kraken/run_tree.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation FT_MLX_DEVICE=cpu
cd $R
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
T() { $PY -m research.venue_kraken.tree "$@" 2>&1 | grep -E "^f[0-9]|^krk_|model keys|REFUSED|verify|Error|Traceback|PASS|FAIL|INCONCL"; return ${pipestatus[1]}; }
RF() { (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$1.json 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*"); }
commit() { local msg=$1; shift; (git add "$@" && git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@") || die "commit: $msg"; }
FOLDS=(f00 f01 f02 f03 f04 f05 f06 f07 f08 f09 f10 f11 f12 f13 f14)

echo "=== B1-T picks $(date)"
for f in $FOLDS; do
  grep -q "\"$f\"" research/venue_kraken/tree_picks.json 2>/dev/null && continue
  T pick --fold $f || die "pick $f"
done
for f in $FOLDS; do T verify --fold $f || die "verify $f"; done
T build || die build
commit "073 B1-T: tree picks (arm 2 thresholds, arm 1 cuts) and plans, before any backtest" \
  research/venue_kraken/tree_picks.json NNNC/NNNC_TB_KRK_CUTS.py evaluation/folds/plan_krk_cs_tree.json evaluation/folds/plan_krk_tb.json \
  research/venue_kraken/run_tree.sh

echo "=== B1-T backtest arm 2 krk_cs_tree $(date)"; RF krk_cs_tree || die "backtest krk_cs_tree"
echo "=== B1-T backtest arm 1 krk_tb $(date)"; RF krk_tb || die "backtest krk_tb"
T check || die "instrument check failed (no P&L read; see tree_instrument.json)"
T verdict || die verdict
commit "073 B1-T: instrument checks and verdict" research/venue_kraken/tree_instrument.json research/venue_kraken/verdict_tree.json
echo "=== B1-T done $(date)"
