#!/bin/zsh
# 073 story 2: the three reference books on Kraken candles + same-device binance.us controls, CPU inference
# (FT_MLX_DEVICE=cpu) so it runs beside m1; sequential (one backtest at a time). Never touches pids 2661 / 41849.
#   nohup research/venue_kraken/run_books.sh > research/venue_kraken/run_books.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
. $HOME/.freqtrade_env
export FT_MLX_DEVICE=cpu
cd $ROOT
for b in w_free_b150w cs_aro cs_aro_all3k; do
  for a in bus krk; do
    echo "=== ${a}_$b $(date)"
    PYTHONPATH=user_data/strategies .venv/bin/python user_data/strategies/evaluation/run_folds.py \
      --plan user_data/strategies/evaluation/folds/plan_${a}_$b.json 2>&1 | grep -E "evaluated|failed|zero_trade|DONE|\*\*\*"
  done
done
cd $R && PYTHONPATH=.:evaluation $ROOT/.venv/bin/python -m research.venue_kraken.books 2>&1 | grep -v Warn
echo "=== done $(date)"
