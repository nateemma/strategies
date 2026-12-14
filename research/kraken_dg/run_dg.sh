#!/bin/zsh
# Kraken g03 agree-stake downgrade arms (research/kraken_dg/preregistration.json; user 2026-12-13).
# CPU only, g03's existing models (FT_MODEL_EVAL_STRICT=1). 1. keys guard  2. arms C, M, B x seeds 1, 2
# 3. share -> placebos (10 per arm and seed)  4. check (no P&L read on failure)  5. verdict  6. commit. Never touches the bots.
#   nohup zsh research/kraken_dg/run_dg.sh >> research/kraken_dg/run_dg.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/dg_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/dg_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/dg_$1_s$2.log; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.kraken_dg.dg "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*"; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|test_strat[.]sh|research[.]flh|research[.]model_check|run_f15[.]sh|run_g03_tree[.]sh" >/dev/null && die "another research job is running"

echo "=== keys $(date)"
G keys || die "model keys / missing models"
echo "=== arms $(date)"
for a in c m b; do RF kn_dg$a 1 || die "arm $a seed 1"; RF kn_dg${a}_2 2 || die "arm $a seed 2"; done
for A in C M B; do for s in 1 2; do G share $A $s || die "share $A $s"; done; done
echo "=== placebos $(date)"
for a in c m b; do for k in 01 02 03 04 05 06 07 08 09 10; do
  RF kn_dg${a}_pl$k 1 || die "placebo $a $k seed 1"; RF kn_dg${a}_pl${k}_2 2 || die "placebo $a $k seed 2"
done; done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_dg/out/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_dg/out NNNC/NNNC_CS_ARO_KN_G03_DGC_PL_SHARE.py NNNC/NNNC_CS_ARO_KN_G03_DGM_PL_SHARE.py NNNC/NNNC_CS_ARO_KN_G03_DGB_PL_SHARE.py)
for f in evaluation/folds/plan_kn_dg*.json evaluation/folds/results_kn_dg*_seed[12].json; do
  case $f in *smoke*) ;; *) [ -f $f ] && O+=($f) ;; esac
done
git add -f -- $O && git commit -q -m "kraken_dg: downgrade arms C/M/B, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
