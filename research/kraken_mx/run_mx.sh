#!/bin/zsh
# 086 Kraken maker exits (research/kraken_mx/preregistration.json): 6 CPU backtests with existing models, instrument
# check (no P&L read on failure), verdict, commit. Never touches bots.
#   nohup zsh research/kraken_mx/run_mx.sh >> research/kraken_mx/out/run_mx.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/mx_$1.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/mx_$1.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/mx_$1.log | rel; }
  return $rc
}
M() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.kraken_mx.mx $1 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_global[.]sh|run_opt[13][.]sh|run_f15h?[.]sh|research[.]flh" >/dev/null && die "another research job is running"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
echo "=== runs $(date)"
RF kn_he2s25mx_1m 1 || die "wf seed 1"
RF kn_he2s25mx_1m_2 2 || die "wf seed 2"
for s in 1 2; do
  RF y22m_he2s25mx_$s $s || die "y22 seed $s"
  RF f15m_he2s25mx_$s $s || die "f15 seed $s"
done
echo "=== check $(date)"
M check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_mx/out/instrument.json)"
echo "=== verdict $(date)"
M verdict || die "verdict"
O=(research/kraken_mx/out research/kraken_mx/sidecar)
for f in evaluation/folds/results_kn_he2s25mx_1m*_seed[12].json evaluation/folds/results_y22m_he2s25mx_*_seed[12].json \
         evaluation/folds/results_f15m_he2s25mx_*_seed[12].json; do
  [ -e $f ] && O+=($f)
done
git add -f -- $O && git commit -q -m "086 maker exits: runs, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
