#!/bin/zsh
# 068 follow-ups (user 2026-11-22 'do 3'): the 2022 third window, then the first forward-extension look; only after the
# 058 m1 matrix AND the 069 model-type chain (research/model_type/run_after_m1.sh) are finished. One heavy job at a time;
# never touches the live bots (pids 2661, 41849).
#   nohup research/wsizer/run_068_after_m1.sh > research/wsizer/run_068.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation:$R/NNNC
cd $R
die() { echo "*** $1 -- stopping $(date)"; exit 1; }

echo "=== waiting for m1 and the 069 chain $(date)"
quiet=0
while true; do
  if pgrep -f "research.flh" >/dev/null || pgrep -f "model_type/run_after_m1.sh" >/dev/null || pgrep -f "run_folds.py" >/dev/null; then quiet=0
  else
    quiet=$((quiet + 1))
    if [ $quiet -ge 3 ]; then
      st=$($PY -m research.flh matrix --matrix research/flh/matrices/m1.json --dry-run 2>/dev/null | grep "^matrix m1")
      n=$(echo $st | sed -E 's/.* ([0-9]+) cells, ([0-9]+) complete.*/\1 \2/')
      echo "   idle: $st $(date)"
      [ "${n% *}" = "${n#* }" ] && break
      quiet=0
    fi
  fi
  sleep 600
done

run_plan() {
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json) || die "run_folds $1"
}

echo "=== 2022: rs_combo_y22 backtest $(date)"; run_plan rs_combo_y22
$PY -m research.wsizer.judge_combo_y22 || die "judge 2022"

echo "=== forward look: Coinbase top-up $(date)"
$PY -m research.xvenue.fetch_coinbase --ext || die "coinbase top-up"
$PY -m research.wsizer.forward_ext plan || die "forward plan"
N=$(ls evaluation/folds/plan_fwd*_width_b150w.json | sed -E 's/.*plan_fwd([0-9]+)_width.*/\1/' | sort -n | tail -1)
echo "=== forward look: backtest fwd$N $(date)"; run_plan fwd${N}_width_b150w
$PY -m research.wsizer.forward_ext refresh || die "fld cache refresh"
$PY -m research.wsizer.forward_ext read || die "forward read"
echo "=== done $(date)"
