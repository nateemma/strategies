#!/bin/zsh
# 073 g03 + Kraken tree combined sizer (research/venue_kraken/preregistration_g03_tree.json; user 2026-12-09/10).
# CPU only, g03's existing models (FT_MODEL_EVAL_STRICT=1: a missing model fails instead of training).
# 1. knots, both seeds, one fold per process  2. apply  3. keys guard  4. arm s1, arm s2, tree-only
# 5. share 1/2 -> placebos s1, s2  6. check (no P&L read on failure)  7. verdict  8. commit. Never touches the bots.
#   nohup zsh research/venue_kraken/run_g03_tree.sh >> research/venue_kraken/run_g03_tree.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/g03t_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\*" /tmp/g03t_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/g03t_$1_s$2.log; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.venue_kraken.g03_tree "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN"; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"

echo "=== knots $(date)"
for s in 1 2; do for i in {0..14}; do f=$(printf "f%02d" $i); G knots $s $f > /tmp/g03t_knots.log || { tail -5 /tmp/g03t_knots.log; die "knots s$s $f"; }; tail -1 /tmp/g03t_knots.log; done; done
G apply || die "apply"
G keys || die "model keys / missing models"

echo "=== arm + tree-only $(date)"
RF kn_g03t 1 || die "arm seed 1"
RF kn_g03t2 2 || die "arm seed 2"
RF kn_g03to 1 || die "tree-only"
G share 1 || die "share 1"
G share 2 || die "share 2"

echo "=== placebos $(date)"
for s in 1 2; do for k in 01 02 03 04 05 06 07 08 09 10; do RF kn_g03t_pl$k $s || die "placebo $k seed $s"; done; done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/venue_kraken/g03_tree/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/venue_kraken/g03_tree NNNC/NNNC_CS_ARO_KN_G03T_PL_SHARE.py
   evaluation/folds/plan_kn_g03t.json evaluation/folds/plan_kn_g03t2.json evaluation/folds/plan_kn_g03to.json)
for f in evaluation/folds/results_kn_g03t_seed1.json evaluation/folds/results_kn_g03t2_seed2.json \
         evaluation/folds/results_kn_g03to_seed1.json evaluation/folds/results_kn_g03t_pl*_seed[12].json; do [ -f $f ] && O+=($f); done
git add -f -- $O && git commit -q -m "073 g03 + tree combined sizer: instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
