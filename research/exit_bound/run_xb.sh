#!/bin/zsh
# 089 exit-decision bounds (research/exit_bound/preregistration.json): 18 CPU backtests with existing models
# (TPX, TMX, HAX x f00-f14, 2022, f15 x seeds 1, 2), instrument check (no P&L read on failure), bound, commit.
# Never touches bots.
#   nohup zsh research/exit_bound/run_xb.sh >> research/exit_bound/out/run_xb.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/xb_$1.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/xb_$1.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/xb_$1.log | rel; }
  return $rc
}
X() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.exit_bound.xb $1 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_global[.]sh|run_opt[13][.]sh|run_f15h?[.]sh|run_mx[a-z0-9_]*[.]sh|run_rest[.]sh|run_pot[.]sh|research[.]flh" >/dev/null \
  && die "another research job is running"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
X keys || die "model keys"
echo "=== runs $(date)"
for v in tpx tmx hax; do
  RF kn_he2s25mx${v}_1m 1 || die "$v wf seed 1"
  RF kn_he2s25mx${v}_1m_2 2 || die "$v wf seed 2"
  for s in 1 2; do
    RF y22m_he2s25mx${v}_$s $s || die "$v y22 seed $s"
    (export FT_CRASH_FLAGS=$R/research/kraken_crash/flags_A1_f15.json FT_BEAR_BTC=$ROOT/user_data/data/kraken_f15/BTC_USDT-15m.feather
     RF f15m_he2s25mx${v}_$s $s) || die "$v f15 seed $s"
  done
done
echo "=== check $(date)"
X check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/exit_bound/out/instrument.json)"
echo "=== bound $(date)"
X bound || die "bound"
O=(research/exit_bound NNNC/_exit_variant.py)
for f in NNNC/NNNC_CS_ARO_KN_G03*CHE2S25MX{TPX,TMX,HAX}.{py,json} \
         evaluation/folds/plan_kn_he2s25mx{tpx,tmx,hax}_1m*.json evaluation/folds/plan_y22m_he2s25mx{tpx,tmx,hax}_*.json \
         evaluation/folds/plan_f15m_he2s25mx{tpx,tmx,hax}_*.json evaluation/folds/plan_kn_mx{tpx,tmx,hax}smoke.json \
         evaluation/folds/results_kn_he2s25mx{tpx,tmx,hax}_1m*_seed[12].json evaluation/folds/results_y22m_he2s25mx{tpx,tmx,hax}_*_seed[12].json \
         evaluation/folds/results_f15m_he2s25mx{tpx,tmx,hax}_*_seed[12].json evaluation/folds/results_kn_mx{tpx,tmx,hax}smoke_seed1.json; do
  [ -e $f ] && O+=($f)
done
git add -f -- $O && git commit -q -m "089 exit-decision bounds: variant runs, instrument, bound

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
