#!/bin/zsh
# 036 cost gate watcher (user 2026-12-08 "yes: ... 3"). Daily after live_pnl_daily.sh: once research/live_pnl/gate.json
# says open and no cost_model.json exists, fit the pre-registered cost model (it refuses while the gate is closed or
# preregistration_cost.json is dirty) and commit it. The restatements (cs_aro, all3k both seeds, liquidity arms,
# capacity) are run by hand afterwards.
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=$R/../../.venv/bin/python
cd $R
[ -f research/live_pnl/cost_model.json ] && exit 0
$PY -c 'import json,sys; sys.exit(0 if json.load(open("research/live_pnl/gate.json"))["open"] else 1)' || exit 0
echo "=== gate open; fitting the cost model $(date)"
PYTHONPATH=.:evaluation $PY -m research.live_pnl.cost_model --fit 2>&1 | tail -30 || { echo "*** fit failed $(date)"; exit 1; }
git add -- research/live_pnl/cost_model.json && git commit -q -m "036: cost model fitted (gate open)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/live_pnl/cost_model.json
echo "=== done $(date)"
