#!/bin/zsh
# 090 phase B arm (research/exit_dec/preregistration_arm.json): TPD / TMD / TTD on f00-f14 + f15 x seeds 1, 2; then the
# arm's hold shares; then 20 placebo runs (f00-f14 seed 1); instrument (no P&L read on failure); verdict; commit.
# CPU backtests with existing models; never touches bots.
#   nohup zsh research/exit_dec/run_arm.sh >> research/exit_dec/out/run_arm.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/xd_$1.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/xd_$1.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/xd_$1.log | rel; }
  return $rc
}
X() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.exit_dec.arm $1 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_xb[.]sh|run_dec[.]sh|run_mx[a-z0-9_]*[.]sh|run_pot[.]sh|research[.]flh" >/dev/null \
  && die "another research job is running"
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
echo "=== keys $(date)"
X keys || die "model keys"
echo "=== arms $(date)"
for v in tpd tmd ttd; do
  RF kn_he2s25mx${v}_1m 1 || die "$v wf seed 1"
  RF kn_he2s25mx${v}_1m_2 2 || die "$v wf seed 2"
  for s in 1 2; do
    (export FT_CRASH_FLAGS=$R/research/kraken_crash/flags_A1_f15.json FT_BEAR_BTC=$ROOT/user_data/data/kraken_f15/BTC_USDT-15m.feather
     RF f15m_he2s25mx${v}_$s $s) || die "$v f15 seed $s"
  done
done
echo "=== share $(date)"
X share || die "share"
echo "=== placebos $(date)"
for a in tpd tmd; do for k in 0 1 2 3 4 5 6 7 8 9; do RF kn_he2s25mx${a}p${k}_1m 1 || die "${a}p$k"; done; done
echo "=== check $(date)"
X check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/exit_dec/out/arm_instrument.json)"
echo "=== verdict $(date)"
X verdict || die "verdict"
O=(research/exit_dec NNNC/_exit_dec.py)
for f in NNNC/NNNC_CS_ARO_KN_G03*CHE2S25MX{TPD,TMD,TTD}{,P[0-9]}{,_f[01][0-9]}{,_s2}.{py,json} \
         evaluation/folds/plan_kn_he2s25mx{tpd,tmd,ttd}{,p[0-9]}_1m{,_2}.json evaluation/folds/plan_f15m_he2s25mx{tpd,tmd,ttd}_[12].json \
         evaluation/folds/plan_kn_mxttdsmoke.json evaluation/folds/results_kn_mxttdsmoke_seed1.json \
         evaluation/folds/results_kn_he2s25mx{tpd,tmd,ttd}{,p[0-9]}_1m{,_2}_seed[12].json \
         evaluation/folds/results_f15m_he2s25mx{tpd,tmd,ttd}_[12]_seed[12].json; do
  [ -e $f ] && O+=($f)
done 2>/dev/null
git add -f -- $O && git commit -q -m "090 arm: runs, instrument, verdict (TPD / TMD / TTD vs MX)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
