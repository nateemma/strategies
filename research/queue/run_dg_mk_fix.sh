#!/bin/zsh
# Reruns after amendment 1 of the downgrade study (research/kraken_dg/preregistration.json) and of the maker Part 2
# (research/kraken_maker/preregistration_part2.json): downgrade C, B + their 40 placebos, then maker E1, E2, E2X + the
# 20 E1 placebos; each study then check (no P&L read on failure) and verdict, and commits. M, its placebos and X are
# not rerun. CPU only, g03's models. Never touches the bots or recorders.
#   nohup zsh research/queue/run_dg_mk_fix.sh >> research/queue/run_dg_mk_fix.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
setopt null_glob
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed, $3 log prefix
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/$3_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/$3_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/$3_$1_s$2.log; }
  return $rc
}
GD() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.kraken_dg.dg "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*"; exit ${pipestatus[1]}); }
GM() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.kraken_maker.mk "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*"; exit ${pipestatus[1]}); }
retire() {  # move the superseded arm records of these runs aside, so run_folds does not skip them as done
  local dst=$R/regime/arms/_superseded_20261215; mkdir -p $dst
  for r in "$@"; do
    for t in $($PY -c "import json,sys;print(' '.join(f['arm_tag'] for f in json.load(open(sys.argv[1]))['folds']))" $R/evaluation/folds/plan_$r.json); do
      mv $R/regime/arms/${t}_F[0-9][0-9].json $R/regime/arms/${t}_s2_F[0-9][0-9].json $dst/ 2>/dev/null
    done
  done
}
commit() {  # $1 message, rest: paths
  local msg=$1; shift
  git add -f -- "$@" && git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@"
}
cd $R
pgrep -f "run_folds[.]py|run_dg[.]sh|run_mk[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"

echo "=== downgrade C, B rerun $(date)"
GD keys || die "dg model keys / missing models"
PLS=(01 02 03 04 05 06 07 08 09 10)
for a in c b; do retire kn_dg$a kn_dg${a}_2; for k in $PLS; do retire kn_dg${a}_pl$k kn_dg${a}_pl${k}_2; done; done
for a in c b; do RF kn_dg$a 1 dg || die "dg arm $a seed 1"; RF kn_dg${a}_2 2 dg || die "dg arm $a seed 2"; done
for A in C B; do for s in 1 2; do GD share $A $s || die "dg share $A $s"; done; done
for a in c b; do for k in $PLS; do
  RF kn_dg${a}_pl$k 1 dg || die "dg placebo $a $k seed 1"; RF kn_dg${a}_pl${k}_2 2 dg || die "dg placebo $a $k seed 2"
done; done
echo "=== downgrade check $(date)"
if GD check; then
  echo "=== downgrade verdict $(date)"
  GD verdict || die "dg verdict"
else
  echo "*** downgrade instrument failed again -- INCONCLUSIVE, no P&L read"
fi
O=(research/kraken_dg/out NNNC/NNNC_CS_ARO_KN_G03_DGC_PL_SHARE.py NNNC/NNNC_CS_ARO_KN_G03_DGB_PL_SHARE.py
   NNNC/NNNC_CS_ARO_KN_G03_DGM_PL_SHARE.py)
for f in evaluation/folds/plan_kn_dg*.json evaluation/folds/results_kn_dg*_seed[12].json; do
  case $f in *smoke*) ;; *) [ -f $f ] && O+=($f) ;; esac
done
commit "kraken_dg: amendment 1 rerun (C, B), instrument, verdict" $O

echo "=== maker E1, E2, E2X rerun $(date)"
GM keys || die "mk model keys / missing models"
for a in e1 e2 e2x; do retire kn_mk$a kn_mk${a}_2; done
for k in $PLS; do retire kn_mke1_pl$k kn_mke1_pl${k}_2; done
for a in e1 e2 e2x; do RF kn_mk$a 1 mk || die "mk arm $a seed 1"; RF kn_mk${a}_2 2 mk || die "mk arm $a seed 2"; done
GM share 1 || die "mk share 1"; GM share 2 || die "mk share 2"
for k in $PLS; do RF kn_mke1_pl$k 1 mk || die "mk placebo $k seed 1"; RF kn_mke1_pl${k}_2 2 mk || die "mk placebo $k seed 2"; done
echo "=== maker check $(date)"
GM check || die "maker instrument failed again -- INCONCLUSIVE, no P&L read (research/kraken_maker/out/instrument_part2.json)"
echo "=== maker verdict $(date)"
GM verdict || die "mk verdict"
O=(research/kraken_maker/out NNNC/NNNC_CS_ARO_KN_G03_MKPL_SHARE.py)
for f in evaluation/folds/plan_kn_mk*.json evaluation/folds/results_kn_mk*_seed[12].json; do
  case $f in *smoke*) ;; *) [ -f $f ] && O+=($f) ;; esac
done
commit "kraken_maker: Part 2 amendment 1 rerun (E1, E2, E2X), instrument, verdict" $O
echo "=== done $(date)"; sysctl vm.swapusage
