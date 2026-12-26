#!/bin/zsh
# 085 Binance global comparison (specs/085-binance-global-comparison): one command for the whole comparison.
# data fetch (checksum-verified) -> convert -> switches -> books -> keys -> 24 CPU backtests (existing models) -> instrument
# check (no P&L read on failure) -> results -> report (docs/BINANCE_GLOBAL.md + README link) -> commit. Never touches bots.
# With book names as arguments: only those books, on the data already converted (the other books keep their recorded runs).
#   nohup zsh research/venue_global/run_global.sh [book ...] >> research/venue_global/out/run_global.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies (script lives in research/venue_global/)
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
setopt nullglob
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/gl_$1.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/gl_$1.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/gl_$1.log | rel; }
  return $rc
}
M() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.venue_global.$1 "${@:2}" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
ALL=(g03 he2s25 cs_aro all3k mx mxvs mxvt)
BK=("$@"); (( $#BK )) || BK=($ALL)
pgrep -f "run_folds[.]py|run_m1[.]sh|run_mk[.]sh|run_hold[.]sh|run_y22[.]sh|run_opt[13][.]sh|run_f15h?[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check|venue_global[.]data fetch" >/dev/null && die "another research job is running"

if [ $# -eq 0 ]; then
echo "=== data $(date)"
M data fetch || die "data fetch (checksum mismatch: see research/venue_global/manifest.json)"
M data convert || die "data convert (research/venue_global/out/data.json)"
M data flags || die "flags"
fi
echo "=== books $(date)"
M books build $BK || die "books build"
M books keys $BK || die "model keys"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
export FT_CRASH_FLAGS=$R/research/venue_global/out/flags_A1_global.json FT_BEAR_BTC=$ROOT/user_data/data/binance_global_priced/BTC_USDT-15m.feather
echo "=== runs $(date)"
for b in $BK; do for p in wf y22 f15; do for s in 1 2; do
  RF gl_${b}_${p}_${s} $s || die "$b $p seed $s"
done; done; done

echo "=== check $(date)"
M readout check $BK || die "instrument failed -- INCONCLUSIVE, no P&L read (research/venue_global/out/instrument.json)"
echo "=== results $(date)"
M readout results > /dev/null || die "results"
M report || die "report"
O=(research/venue_global/out research/venue_global/manifest.json docs/BINANCE_GLOBAL.md README.md)
for f in evaluation/folds/plan_gl_*.json evaluation/folds/results_gl_*_seed[12].json config/config_wf_global_*.json NNNC/*_GL.py NNNC/*_GL.json NNNC/*MX*_GL_f*.py NNNC/*MX*_GL_f*.json NNNC/NNNC_CS_ARO_ALL3K_Y22.py; do
  [ -e $f ] && O+=($f)
done
git add -f -- $O && git commit -q -m "085 Binance global comparison: data, runs, instrument, results, report

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
