#!/bin/zsh
# calib_sizer candidate stack part A (preregistration_stack.json): stack + 10 run placebos on all3k, CPU only, beside the GPU queue.
# Never touches the live bots or depth recorders.
#   nohup zsh research/calib_sizer/run_stack.sh >> research/calib_sizer/run_stack.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu
for t in krk_cs_vetor_all3k_bw krk_cs_vpra{1..10}_bw; do
  echo "=== $t $(date)"
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$t.json 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*")
done
cd $R
PYTHONPATH=.:evaluation:NNNC $PY -m research.calib_sizer.stack check || { echo "*** instrument failed -- no P&L read $(date)"; exit 1; }
PYTHONPATH=.:evaluation:NNNC $PY -m research.calib_sizer.stack verdict
git add research/calib_sizer/stack_instrument.json research/calib_sizer/stack_verdict.json
git commit -q -m "calib_sizer: Kraken tree veto arm -- Kraken candidate stack part A instrument + tiered verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/calib_sizer/stack_instrument.json research/calib_sizer/stack_verdict.json
echo "=== done $(date)"; sysctl vm.swapusage
