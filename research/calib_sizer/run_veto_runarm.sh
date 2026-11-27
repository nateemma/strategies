#!/bin/zsh
# calib_sizer veto arm (preregistration_veto_arm.json): amendment 2: run-level arm, CPU only, beside the GPU queue.
# Never touches the live bots or depth recorders.
#   nohup zsh research/calib_sizer/run_veto_runarm.sh >> research/calib_sizer/run_veto_runarm.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu
for t in krk_cs_vetor_bw; do
  echo "=== $t $(date)"
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$t.json 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*")
done
cd $R
PYTHONPATH=.:evaluation:NNNC $PY -m research.calib_sizer.veto_arm check --runarm || { echo "*** instrument failed -- no P&L read $(date)"; exit 1; }
PYTHONPATH=.:evaluation:NNNC $PY -m research.calib_sizer.veto_arm verdict --runarm
git add research/calib_sizer/veto_instrument_runarm.json research/calib_sizer/veto_verdict_runarm.json
git commit -q -m "calib_sizer: Kraken tree veto arm -- run-level arm (amendment 2) instrument + verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/calib_sizer/veto_instrument_runarm.json research/calib_sizer/veto_verdict_runarm.json
echo "=== done $(date)"; sysctl vm.swapusage
