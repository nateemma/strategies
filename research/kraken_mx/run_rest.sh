#!/bin/zsh
# 087 maker exits with a shorter rest (research/kraken_mx/preregistration_rest.json): 12 CPU backtests with existing models
# (R2, R5 x f00-f14, 2022, f15 x seeds 1, 2), instrument check (no P&L read on failure), verdict, commit. Never touches bots.
#   nohup zsh research/kraken_mx/run_rest.sh >> research/kraken_mx/out_rest/run_rest.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/mxr_$1.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/mxr_$1.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/mxr_$1.log | rel; }
  return $rc
}
M() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.kraken_mx.rest $1 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_global[.]sh|run_opt[13][.]sh|run_f15h?[.]sh|run_mx[a-z0-9_]*[.]sh|research[.]flh" >/dev/null && die "another research job is running"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
echo "=== runs $(date)"
for n in 2 5; do
  RF kn_he2s25mxr${n}_1m 1 || die "R$n wf seed 1"
  RF kn_he2s25mxr${n}_1m_2 2 || die "R$n wf seed 2"
  for s in 1 2; do
    RF y22m_he2s25mxr${n}_$s $s || die "R$n y22 seed $s"
    (export FT_CRASH_FLAGS=$R/research/kraken_crash/flags_A1_f15.json FT_BEAR_BTC=$ROOT/user_data/data/kraken_f15/BTC_USDT-15m.feather
     RF f15m_he2s25mxr${n}_$s $s) || die "R$n f15 seed $s"
  done
done
echo "=== check $(date)"
M check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_mx/out_rest/R*/instrument.json)"
echo "=== verdict $(date)"
M verdict || die "verdict"
O=(research/kraken_mx/out_rest research/kraken_mx/sidecar)
for f in evaluation/folds/results_kn_he2s25mxr[25]_1m*_seed[12].json evaluation/folds/results_y22m_he2s25mxr[25]_*_seed[12].json \
         evaluation/folds/results_f15m_he2s25mxr[25]_*_seed[12].json; do
  [ -e $f ] && O+=($f)
done
git add -f -- $O && git commit -q -m "087 shorter rest: runs, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
