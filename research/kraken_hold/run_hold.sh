#!/bin/zsh
# 082 Kraken crash-entry hold (research/kraken_hold/preregistration.json): H x seeds 1+2; 20 placebos;
# check (no P&L read on failure); verdict; commit. CPU only, g03's models. Never touches the bots.
#   nohup zsh research/kraken_hold/run_hold.sh >> research/kraken_hold/run_hold.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies (script lives in research/kraken_hold/)
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/ch_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/ch_$1_s$2.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/ch_$1_s$2.log | rel; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.kraken_hold.hold "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_m1[.]sh|run_mk[.]sh|run_timing[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"
echo "=== keys $(date)"
G keys || die "model keys"
echo "=== arm $(date)"
RF kn_ch 1 || die "arm seed 1"; RF kn_ch_2 2 || die "arm seed 2"
echo "=== placebos $(date)"
for k in 01 02 03 04 05 06 07 08 09 10; do
  RF kn_ch_pl$k 1 || die "placebo $k seed 1"; RF kn_ch_pl${k}_2 2 || die "placebo $k seed 2"
done
echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_hold/out/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_hold/out research/kraken_hold/run_hold.log)
for f in evaluation/folds/results_kn_ch*_seed[12].json; do [ -f $f ] && O+=($f); done
git add -f -- $O && git commit -q -m "082 kraken crash hold: arm, placebos, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
