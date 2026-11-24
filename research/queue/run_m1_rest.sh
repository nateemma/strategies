#!/bin/zsh
# 058 m1, the paused cells (m1.json "paused": the other three labels at W64 / W256). GPU queue (user 2026-11-24):
# m1 (to ret_sign W256) -> 070 stage 2 -> 069 -> 068 -> 071 -> 073 Phase B -> THIS -> m1c. Waits until all of those
# chains have exited and nothing heavy runs (3 idle checks 10 min apart), removes "paused" from m1.json (committed,
# path-limited) and runs m1 to 122/122. Lives outside research/flh/ (other chains' `pgrep -f "research.flh"`).
#   nohup zsh research/queue/run_m1_rest.sh >> research/queue/run_m1_rest.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=/Users/philprice95/projects/freqtrade/.venv/bin/python
. $HOME/.freqtrade_env
export PYTHONPATH=$R:$R/evaluation
cd $R
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
M=research/flh/matrices/m1.json
echo "=== waiting for m1 (paused part), 070 stage 2, 069, 068, 071 and 073 Phase B $(date)"
quiet=0
while true; do
  if pgrep -f "pair_universe/run_stage2_after_m1.sh|model_type/run_after_m1.sh|wsizer/run_068_after_m1.sh|venue_price/run_after_m1.sh|venue_kraken/run_phase_b.sh|queue/pause_m1_after_retsign.sh|run_folds.py" >/dev/null \
     || pgrep -f "research[.]flh" >/dev/null; then quiet=0
  else
    quiet=$((quiet + 1))
    [ $quiet -ge 3 ] && break
  fi
  sleep 600
done
echo "=== resuming m1 $(date)"
$PY -c '
import json
p = "research/flh/matrices/m1.json"
m = json.load(open(p))
if m.pop("paused", None) is not None:
    m["note"] += " Resumed by research/queue/run_m1_rest.sh: paused removed (cells unchanged)."
    open(p, "w").write(json.dumps(m, indent=1) + "\n")
' || die "unpause"
git add -- $M && git commit -q -m "058 m1: resume the paused cells (queue reached research/queue/run_m1_rest.sh)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $M || echo "   (nothing to commit)"
$PY -m research.flh matrix --matrix $M >> research/flh/matrices/m1.log 2>&1
n=$($PY -m research.flh matrix --matrix $M --dry-run 2>/dev/null | grep "^matrix m1" | sed -E 's/.* ([0-9]+) cells, ([0-9]+) complete.*/\1 \2/')
echo "   m1 $n $(date)"
[ "${n% *}" = "${n#* }" ] || die "m1 incomplete ($n)"
echo "=== done $(date)"
