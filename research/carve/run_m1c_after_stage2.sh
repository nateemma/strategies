#!/bin/zsh
# 058 m1c (research/flh/matrices/m1c.json: plain v2, Model Carving loop4 / loop4c, L0 head+FFN gates l0w / l0s on the
# m1 lead cell), then the gate report (research/flh/carve.py report -> m1c_gates.json). GPU queue: LAST (user 2026-11-24:
# "move to the end of the queue ... not really essential for the other ongoing studies"):
# m1 (to ret_sign W256) -> 070 stage 2 -> 069 -> 068 -> 071 -> 073 Phase B -> m1 paused cells (research/queue/run_m1_rest.sh)
# -> THIS. Starts only when every one of those chains has exited,
# no research.flh / run_folds process is alive (3 idle checks 10 min apart) AND m1 is complete. Never touches the live
# bots or recorders. (File name kept from its first queue slot.)
# Lives outside research/flh/ on purpose: other chains detect m1 with `pgrep -f "research.flh"`, which would match a
# research/flh/ path in this script's own command line and deadlock the queue.
#   nohup zsh research/carve/run_m1c_after_stage2.sh >> research/flh/matrices/m1c.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=/Users/philprice95/projects/freqtrade/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation
cd $R
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
complete() { $PY -m research.flh matrix --matrix $1 --dry-run 2>/dev/null | grep "^matrix" | sed -E 's/.* ([0-9]+) cells, ([0-9]+) complete.*/\1 \2/'; }

echo "=== waiting for m1, 070 stage 2, 069, 068, 071 and 073 Phase B $(date)"
quiet=0
while true; do
  # [.] matches only the module name (a bare "." would also match research/flh/ paths)
  if pgrep -f "pair_universe/run_stage2_after_m1.sh|model_type/run_after_m1.sh|wsizer/run_068_after_m1.sh|venue_price/run_after_m1.sh|venue_kraken/run_phase_b.sh|queue/run_m1_rest.sh|queue/pause_m1_after_retsign.sh|run_folds.py" >/dev/null \
     || pgrep -f "research[.]flh" >/dev/null; then quiet=0
  else
    quiet=$((quiet + 1))
    if [ $quiet -ge 3 ]; then
      n=$(complete research/flh/matrices/m1.json)
      echo "   idle; m1 $n $(date)"
      [ "${n% *}" = "${n#* }" ] && break
      quiet=0
    fi
  fi
  sleep 600
done
echo "=== m1c $(date)"
$PY -m research.flh matrix --matrix research/flh/matrices/m1c.json 2>&1 | grep -vE "freqtrade|INFO|Override|'market'|minutes'"
rc=${pipestatus[1]}; [ $rc -eq 0 ] || die "m1c matrix rc=$rc"
n=$(complete research/flh/matrices/m1c.json)
[ "${n% *}" = "${n#* }" ] || die "m1c incomplete ($n)"
$PY -m research.flh table --matrix research/flh/matrices/m1c.json --out research/flh/matrices/m1c_table.md 2>/dev/null | tail -3
$PY -m research.flh.carve research/flh/matrices/m1c.json > /dev/null 2>&1 || die "gate report"
echo "=== done $(date)"
