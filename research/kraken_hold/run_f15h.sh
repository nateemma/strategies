#!/bin/zsh
# 082 amendment 5 (research/kraken_hold/preregistration.json): HE2+S25 vs g03 / E2 / HE2 on f15 at 1m; CPU only, f15's models.
# books g03 E2 HE2 HE2S25 x seeds 1+2 on kraken_f15 (1m); f15 crash flags + BTC via FT_CRASH_FLAGS / FT_BEAR_BTC; check; verdict; commit.
# Never touches the bots / recorders.
#   nohup zsh research/kraken_hold/run_f15h.sh >> research/kraken_hold/run_f15h.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies (script lives in research/kraken_hold/)
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/f15h_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/f15h_$1_s$2.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/f15h_$1_s$2.log | rel; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.kraken_hold.f15h "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_m1[.]sh|run_mk[.]sh|run_timing[.]sh|run_hold[.]sh|run_y22[.]sh|run_opt1[.]sh|run_opt3[.]sh|run_f15[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
export FT_CRASH_FLAGS=$R/research/kraken_crash/flags_A1_f15.json FT_BEAR_BTC=$ROOT/user_data/data/kraken_f15/BTC_USDT-15m.feather
G keys || die "model keys"
echo "=== f15 books, 1m $(date)"
for l in g03 e2 he2 he2s25; do RF f15m_${l}_1 1 || die "$l seed 1"; RF f15m_${l}_2 2 || die "$l seed 2"; done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_hold/out_f15/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_hold/out_f15 research/kraken_hold/run_f15h.log)
for f in evaluation/folds/results_f15m_*_seed[12].json research/kraken_hold/out_f15 ; do
  [ -e $f ] && O+=($f)
done
git add -f -- $O && git commit -q -m "082 amendment 5: HE2+S25 vs g03 / E2 / HE2 on f15 at 1m -- instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
