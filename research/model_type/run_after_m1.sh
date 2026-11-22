#!/bin/zsh
# 069 model-type check: run cs_tree then cs_lin, one heavy step at a time, only after the 058 m1 matrix is
# complete (user 2026-11-22: retrains wait until m1 finishes). Never touches the live bots (pids 2661, 41849).
#   nohup research/model_type/run_after_m1.sh > research/model_type/run.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation
cd $R
FOLDS=(f00 f01 f02 f03 f04 f05 f06 f07 f08 f09 f10 f11 f12 f13 f14)
die() { echo "*** $1 -- stopping $(date)"; exit 1; }

echo "=== waiting for m1 to complete $(date)"
quiet=0
while true; do
  if pgrep -f "research.flh" >/dev/null; then quiet=0
  else
    quiet=$((quiet + 1))
    if [ $quiet -ge 3 ]; then
      st=$($PY -m research.flh matrix --matrix research/flh/matrices/m1.json --dry-run 2>/dev/null | grep "^matrix m1")
      echo "   m1 idle: $st $(date)"
      n=$(echo $st | sed -E 's/.* ([0-9]+) cells, ([0-9]+) complete.*/\1 \2/')
      [ "${n% *}" = "${n#* }" ] && break
      quiet=0
    fi
  fi
  sleep 600
done
echo "=== m1 complete $(date)"

run_plan() {
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json) || die "run_folds $1"
}

echo "=== cs_tree: thresholds $(date)"
for f in $FOLDS; do
  $PY -m research.model_type.tree.pick --fold $f || die "tree pick $f"
  $PY -m research.model_type.tree.pick --fold $f --verify || die "tree verify $f"
done
echo "=== cs_tree: backtest $(date)"; run_plan cs_tree
$PY -m research.model_type.tree.instrument; $PY -m research.model_type.tree.judge

echo "=== cs_lin: train $(date)"
$PY -m research.candidate_training.train --model LIN || die "lin train"
$PY -m research.nnnc_framework.signals --models LIN || die "lin signals"
for f in $FOLDS; do
  $PY -m research.control_sizer.pick --plan plan_cs_lin.json --fold $f || die "lin pick $f"
  $PY -m research.control_sizer.pick --plan plan_cs_lin.json --fold $f --verify || die "lin verify $f"
done
echo "=== cs_lin: backtest $(date)"; run_plan cs_lin
$PY -m research.model_type.lin.instrument; $PY -m research.model_type.lin.judge
echo "=== done $(date)"
