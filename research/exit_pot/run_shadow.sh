#!/bin/zsh
# 088 live path (research/exit_pot/preregistration_shadow.json): parity check, then shadow-score the Kraken dry-run
# bot's new custom exits with the frozen candle-only rule; commits the outputs. Read-only on the bot (DB copy).
# Prints before each exit only -- no outcome before the f16 verdict (f16 amendment 9). Re-run any time:
#   zsh research/exit_pot/run_shadow.sh >> research/exit_pot/out/run_shadow.log 2>&1
R=${0:A:h:h:h}    # user_data/strategies
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }
S() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.exit_pot.shadow "$@" 2>&1 | grep -vE "Warn|qtpylib" | rel; exit ${pipestatus[1]}); }
cd $R
echo "=== parity $(date)"; S parity || { echo "*** parity FAILED -- no shadow scoring"; exit 1; }
echo "=== shadow $(date)"; S shadow || echo "*** shadow instrument failed (see out/shadow.json)"
O=(research/exit_pot/out/shadow_parity.json research/exit_pot/out/shadow.csv research/exit_pot/out/shadow.json research/exit_pot/shadow.py research/exit_pot/run_shadow.sh)
git add -- $O && git commit -q -m "088 live path: shadow scoring of the Kraken dry-run exits (candle-only rule)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
