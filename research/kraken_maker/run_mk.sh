#!/bin/zsh
# Kraken maker execution, Part 2 (research/kraken_maker/preregistration_part2.json; user 2026-12-15).
# Waits for the downgrade study's runner (run_dg.sh) to finish, then: keys; E1, E2, X, E2X x seeds 1, 2; share; 20 E1
# placebos; check (no P&L read on failure); verdict; commit. CPU only, g03's models. Never touches the bots.
#   nohup zsh research/kraken_maker/run_mk.sh >> research/kraken_maker/run_mk.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/mk_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/mk_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/mk_$1_s$2.log; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.kraken_maker.mk "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*"; exit ${pipestatus[1]}); }
cd $R
echo "=== waiting for the downgrade study $(date)"
while pgrep -f "run_dg[.]sh" > /dev/null; do sleep 300; done
pgrep -f "run_folds[.]py|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"

echo "=== keys $(date)"
G keys || die "model keys / missing models"
echo "=== arms $(date)"
for a in e1 e2 x e2x; do RF kn_mk$a 1 || die "arm $a seed 1"; RF kn_mk${a}_2 2 || die "arm $a seed 2"; done
G share 1 || die "share 1"; G share 2 || die "share 2"
echo "=== placebos $(date)"
for k in 01 02 03 04 05 06 07 08 09 10; do
  RF kn_mke1_pl$k 1 || die "placebo $k seed 1"; RF kn_mke1_pl${k}_2 2 || die "placebo $k seed 2"
done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_maker/out/instrument_part2.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_maker/out NNNC/NNNC_CS_ARO_KN_G03_MKPL_SHARE.py)
for f in evaluation/folds/plan_kn_mk*.json evaluation/folds/results_kn_mk*_seed[12].json; do
  case $f in *smoke*) ;; *) [ -f $f ] && O+=($f) ;; esac
done
git add -f -- $O && git commit -q -m "kraken_maker: Part 2 arms E1/E2/X/E2X, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
