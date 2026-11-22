#!/bin/zsh
# 073 A1: $50k twins (cs_aro, cs_aro_all3k) on binance.us and Kraken candles, frozen models, CPU, sequential.
ROOT=/Users/philprice95/projects/freqtrade
. $HOME/.freqtrade_env
export FT_MLX_DEVICE=cpu
cd $ROOT
for b in cs_aro cs_aro_all3k; do for a in bus krk; do
  echo "=== ${a}_${b}_50k $(date)"
  PYTHONPATH=user_data/strategies nice .venv/bin/python user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_${a}_${b}_50k.json 2>&1 \
    | grep -E "DONE|failed|zero_trade|\*\*\*"
done; done
cd user_data/strategies && PYTHONPATH=.:evaluation $ROOT/.venv/bin/python -m research.venue_kraken.tiers 2>&1 | grep -v Warn
echo "=== done $(date)"
