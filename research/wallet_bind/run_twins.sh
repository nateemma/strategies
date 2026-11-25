#!/bin/zsh
# wallet_bind: 10M / 50M-wallet twins of the Kraken all3k books (stake unchanged), CPU only, beside the GPU queue.
# Descriptive (how much the wallet cost these books), no adoption rule. Never touches the live bots or depth recorders.
#   nohup zsh research/wallet_bind/run_twins.sh >> research/wallet_bind/run_twins.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export FT_MLX_DEVICE=cpu
for t in krk_cs_aro_all3k_bw krk_cs_aro_all3k_50k_bw; do
  echo "=== $t $(date)"
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$t.json 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*")
done
echo "=== done $(date)"; sysctl vm.swapusage
