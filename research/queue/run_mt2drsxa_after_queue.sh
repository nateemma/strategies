#!/bin/zsh
# 058 follow-up mt2drsxa (research/nnmt2/rsxa/preregistration.json): NNMT2 mt2d with the signal head on the 48-bar return
# sign + 26 cross-asset inputs. User 2026-12-07 ("queue a test of NMT2 using the 'best' look forward label set";
# chose ret_sign + cross-asset, card + standalone). GPU training, so it waits until the 073 B4 mainline runner and
# any test_strat / run_folds / research.flh process have exited (3 idle checks 10 min apart). Then: 15-fold train +
# backtest (run_folds, seed 1) -> 057 card (model_check all, nnmt2 adapter) -> judge -> commit.
# Never touches the live bots / recorders. Lives outside research/flh/.
#   nohup zsh research/queue/run_mt2drsxa_after_queue.sh >> research/nnmt2/rsxa/run.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
unset FT_MLX_DEVICE
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
echo "=== mt2drsxa: waiting for B4 and any trainer $(date)"
quiet=0
while [ $quiet -lt 3 ]; do
  if pgrep -f "run_b4_mainline_after_queue[.]sh|research[.]flh|run_folds[.]py|test_strat[.]sh|research[.]model_check" >/dev/null
  then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 600
done
cd $R
export PYTHONPATH=.:evaluation
echo "=== train + backtest 15 folds $(date)"; sysctl vm.swapusage
$PY evaluation/run_folds.py --plan evaluation/folds/plan_mt2drsxa.json > research/nnmt2/rsxa/run_folds.log 2>&1
grep -q "DONE 15/15" research/nnmt2/rsxa/run_folds.log || die "run_folds did not finish 15/15 (research/nnmt2/rsxa/run_folds.log)"
echo "=== 057 card $(date)"
$PY -m research.model_check all --adapter nnmt2 --plan evaluation/folds/plan_mt2drsxa.json > research/nnmt2/rsxa/card.log 2>&1
C=research/model_check/runs/nnmt2__NNMT2_LR_RI_TBA_BT_DIR_RSXA__058_mt2drsxa
[ -f $C/card.md ] || die "no card (research/nnmt2/rsxa/card.log)"
echo "=== judge $(date)"
$PY -m research.nnmt2.rsxa.judge 2>&1 | grep -vE "Warn|qtpylib" || die "judge"
F=(research/nnmt2/rsxa/verdict.json $C/card.md $C/report.json evaluation/folds/results_058_mt2drsxa_seed1.json)
git add -f -- $F && git commit -q -m "058 mt2drsxa (NNMT2 signal head: ret_sign_h48 + cross-asset inputs): card + standalone vs mt2d

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $F
echo "=== done $(date)"; sysctl vm.swapusage
