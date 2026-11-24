#!/bin/zsh
# 058 m1 pause (user 2026-11-24: "pause m1 after the ret_sign W256 cells"). The running m1 process loaded its cell list at
# start, so it would carry on into the paused cells; this stops it once every non-paused m1 cell is complete (report
# card written). The cell it has just begun is lost (minutes; an interrupted cell restarts from scratch when resumed).
# Lives outside research/flh/ (other chains' `pgrep -f "research.flh"` would match that path).
#   nohup zsh research/queue/pause_m1_after_retsign.sh >> research/queue/pause_m1.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=/Users/philprice95/projects/freqtrade/.venv/bin/python
export PYTHONPATH=$R:$R/evaluation
cd $R
echo "=== watching m1 $(date)"
while true; do
  pid=$(pgrep -f "research[.]flh matrix --matrix research/flh/matrices/m1.json$")
  [ -z "$pid" ] && { echo "m1 process gone -- nothing to stop $(date)"; exit 0; }
  n=$($PY -m research.flh matrix --matrix research/flh/matrices/m1.json --dry-run 2>/dev/null | grep "^matrix m1" \
      | sed -E 's/.* ([0-9]+) cells, ([0-9]+) complete.*/\1 \2/')
  if [ -n "$n" ] && [ "${n% *}" = "${n#* }" ]; then
    echo "   m1 non-paused cells complete ($n); stopping pid $pid $(date)"
    kill $pid
    echo "--- m1 PAUSED by research/queue/pause_m1_after_retsign.sh (paused cells resume via research/queue/run_m1_rest.sh) $(date)" \
      >> research/flh/matrices/m1.log
    exit 0
  fi
  sleep 120
done
