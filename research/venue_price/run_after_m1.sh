#!/bin/zsh
# 071 venue-price test: one Coinbase-priced backtest of w_free_b150w (frozen models), then the reading. Runs only after
# m1, the 069 chain and the 068 chain have finished (one heavy job at a time). Never touches pids 2661 / 41849.
#   nohup research/venue_price/run_after_m1.sh > research/venue_price/run.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation
cd $R
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
echo "=== waiting for m1, 069 and 068 chains $(date)"
quiet=0
while true; do
  if pgrep -f "research.flh" >/dev/null || pgrep -f "model_type/run_after_m1.sh" >/dev/null || pgrep -f "wsizer/run_068_after_m1.sh" >/dev/null \
     || pgrep -f "run_folds.py" >/dev/null; then quiet=0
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
$PY -m research.venue_price.convert || die "convert"
echo "=== cbp_w_free_b150w backtest $(date)"
(cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
   --plan user_data/strategies/evaluation/folds/plan_cbp_w_free_b150w.json) || die "run_folds"
$PY -m research.venue_price.judge || die "judge"
echo "=== done $(date)"
