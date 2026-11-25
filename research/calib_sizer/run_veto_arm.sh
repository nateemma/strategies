#!/bin/zsh
# calib_sizer veto arm (preregistration_veto_arm.json): arm + 5 random-veto placebos, CPU only, beside the GPU queue.
# Never touches the live bots or depth recorders.
#   nohup zsh research/calib_sizer/run_veto_arm.sh >> research/calib_sizer/run_veto_arm.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu
for t in krk_cs_veto_bw krk_cs_vpl1_bw krk_cs_vpl2_bw krk_cs_vpl3_bw krk_cs_vpl4_bw krk_cs_vpl5_bw; do
  echo "=== $t $(date)"
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py --plan user_data/strategies/evaluation/folds/plan_$t.json 2>&1 | grep -E "DONE|failed|zero_trade|training on|\*\*\*")
done
cd $R
PYTHONPATH=.:evaluation:NNNC $PY -m research.calib_sizer.veto_arm check || { echo "*** instrument failed -- no P&L read $(date)"; exit 1; }
PYTHONPATH=.:evaluation:NNNC $PY -m research.calib_sizer.veto_arm verdict
git add research/calib_sizer/veto_instrument.json research/calib_sizer/veto_verdict.json
git commit -q -m "calib_sizer: Kraken tree veto arm -- instrument + verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/calib_sizer/veto_instrument.json research/calib_sizer/veto_verdict.json
echo "=== done $(date)"; sysctl vm.swapusage
