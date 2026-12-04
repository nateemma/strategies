#!/bin/zsh
# 073 B4 mainline Kraken model (research/venue_kraken/preregistration_phaseB.json B4_mainline; engineering, no P&L read).
# User 2026-12-04: "g03, queue last". GPU training, so it waits until m1c, the stacking screen and the cs_aro 2022 seed-2
# job (and anything they launch) have exited and no research.flh / run_folds / test_strat process is alive
# (3 idle checks 10 min apart). Then: train NNNC_CS_ARO_KN_G03 as a mainline model on Kraken candles 20210101-20260907
# (test_strat.sh -f, MLX_SEED=1), check (Kraken datadir in the log, mainline weights resolved by both the training and
# the /USD dry-run config), pick the agree threshold (share 0.5, training tail; NOT applied), commit b4_mainline.json.
# Never touches the live bots / recorders. Lives outside research/flh/.
#   nohup zsh research/queue/run_b4_mainline_after_queue.sh >> research/venue_kraken/run_phase_b.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
unset FT_MLX_DEVICE
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
echo "=== B4 mainline: waiting for m1c, stacking, cs_aro seed 2 $(date)"
quiet=0
while [ $quiet -lt 3 ]; do
  if pgrep -f "run_m1c_after_stage2[.]sh|run_stack_nets_after_queue[.]sh|run_y22cs_aro_s2_after_queue[.]sh|research[.]flh|run_folds[.]py|test_strat[.]sh" >/dev/null
  then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 600
done
echo "=== train NNNC_CS_ARO_KN_G03 mainline $(date)"; sysctl vm.swapusage
(cd $ROOT && PATH="$ROOT/.venv/bin:$PATH" MLX_SEED=1 zsh user_data/strategies/scripts/test_strat.sh \
   -c user_data/strategies/config/config_wf_krk.json -f -t 20210101-20260907 NNNC NNNC_CS_ARO_KN_G03 \
   > /tmp/b4_train_NNNC_CS_ARO_KN_G03.log 2>&1)
echo "   test_strat rc=$? (not evidence; check follows)"
cd $R
export PYTHONPATH=.:evaluation
$PY -m research.venue_kraken.mainline check 2>&1 | grep -vE "Warn|qtpylib"; [ ${pipestatus[1]} -eq 0 ] || die "B4 check (see research/venue_kraken/b4_mainline.json)"
$PY -m research.venue_kraken.mainline pick 2>&1 | grep -vE "Warn|qtpylib"; [ ${pipestatus[1]} -eq 0 ] || die "B4 pick"
git add -- research/venue_kraken/b4_mainline.json && git commit -q -m "073 B4: mainline Kraken model (g03) trained + checked; agree threshold picked (not applied)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/venue_kraken/b4_mainline.json
echo "=== done $(date)"; sysctl vm.swapusage
