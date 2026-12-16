#!/bin/zsh
# Kraken maker E2, 1-minute check (research/kraken_maker/preregistration_m1.json): g03 and E2 with timeframe_detail 1m,
# seeds 1 + 2, f00-f14; check (no P&L read on failure); verdict; commit. CPU only, g03's models. Never touches the bots.
#   nohup zsh research/kraken_maker/run_m1.sh >> research/kraken_maker/run_m1.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/m1_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/m1_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/m1_$1_s$2.log; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.kraken_maker.m1 "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*"; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_dg[.]sh|run_mk[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"
echo "=== keys $(date)"
G keys || die "model keys"
echo "=== books $(date)"
RF kn_mke2_1m 1 || die "E2 seed 1"; RF kn_mke2_1m_2 2 || die "E2 seed 2"
RF kn_g03_1m 1 || die "g03 seed 1"; RF kn_g03_1m_2 2 || die "g03 seed 2"
echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_maker/out/instrument_m1.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_maker/out/instrument_m1.json research/kraken_maker/out/verdict_m1.json)
for f in evaluation/folds/results_kn_g03_1m*_seed[12].json evaluation/folds/results_kn_mke2_1m*_seed[12].json; do [ -f $f ] && O+=($f); done
git add -f -- $O && git commit -q -m "kraken_maker: E2 1-minute check, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
