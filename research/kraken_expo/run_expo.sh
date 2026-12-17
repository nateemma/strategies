#!/bin/zsh
# 080 Kraken crash-exposure limits (research/kraken_expo/preregistration.json): S, K x seeds 1+2; share; 40 placebos;
# check (no P&L read on failure); verdict; commit. CPU only, g03's models. Never touches the bots.
#   nohup zsh research/kraken_expo/run_expo.sh >> research/kraken_expo/run_expo.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies (script lives in research/kraken_expo/)
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/ce_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/ce_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/ce_$1_s$2.log; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.kraken_expo.expo "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*"; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_m1[.]sh|run_mk[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"
echo "=== keys $(date)"
G keys || die "model keys"
echo "=== arms $(date)"
for a in s k; do RF kn_ce$a 1 || die "arm $a seed 1"; RF kn_ce${a}_2 2 || die "arm $a seed 2"; done
G share 1 || die "share 1"; G share 2 || die "share 2"
echo "=== placebos $(date)"
for a in s k; do for k in 01 02 03 04 05 06 07 08 09 10; do
  RF kn_ce${a}_pl$k 1 || die "placebo $a $k seed 1"; RF kn_ce${a}_pl${k}_2 2 || die "placebo $a $k seed 2"
done; done
echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_expo/out/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_expo/out NNNC/NNNC_CS_ARO_KN_G03_CE_SHARE.py research/kraken_expo/run_expo.log)
for f in evaluation/folds/results_kn_ce*_seed[12].json; do [ -f $f ] && O+=($f); done
git add -f -- $O && git commit -q -m "080 kraken crash exposure: arms, placebos, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
