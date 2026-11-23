#!/bin/zsh
# 070 stage 2 (preregistration.json + amendments 1-2): signal tables for the eligible pairs (MLX inference, one fold
# per process), then select -> compare -> verdict. Runs only after the 058 m1 matrix is complete; queued BEFORE the
# 069 chain (user 2026-11-23: "queue stage 2 after m1, before 069"; 069's waiter waits for this script to exit).
# Never touches the live bots or the depth recorders.
#   nohup zsh research/pair_universe/run_stage2_after_m1.sh >> research/pair_universe/run_stage2.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=/Users/philprice95/projects/freqtrade/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation
cd $R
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

S() { echo "--- stage2 $* $(date)"; $PY -m research.pair_universe.stage2 "$@" 2>&1 | grep -v Warn; return ${pipestatus[1]}; }
while true; do
  S tables --run pu1 --next; rc=$?
  [ $rc -eq 3 ] && continue
  [ $rc -eq 0 ] && break
  die "tables rc=$rc"
done
S select --run pu1 || die select
S compare --run pu1 || die compare
S verdict || die verdict
echo "=== done $(date)"
