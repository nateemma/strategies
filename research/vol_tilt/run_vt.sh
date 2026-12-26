#!/bin/zsh
# 104 volatility tilt: keys, smoke, arm, placebos, instrument (no P&L read on failure), verdict, commit of its own files.
# CPU backtests with existing models; never touches bots.
#   nohup caffeinate -i zsh research/vol_tilt/run_vt.sh >> research/vol_tilt/out/run_vt.log 2>&1 &
R=${0:A:h:h:h}; ROOT=${R:h:h}; PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
setopt nullglob
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/vt_$1.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/vt_$1.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/vt_$1.log | rel; }
  return $rc
}
X() { (cd $R && PYTHONPATH=.:evaluation:NNNC:utils $PY -W ignore -m research.vol_tilt.vt "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
say() { echo "=== $1 $(date)"; }
bad() { echo "*** $1 -- stopping $(date)"; return 1; }
cd $R; export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1

study() {
  say keys; X keys || { bad keys; return 1; }
  say smoke; RF kn_mxvtsmoke 1 && X smoke || { bad smoke; return 1; }
  say arm
  RF kn_he2s25mxvt_1m 1 && RF kn_he2s25mxvt_1m_2 2 || { bad "arm f00-f14"; return 1; }
  for s in 1 2; do
    RF y22m_he2s25mxvt_$s $s || { bad "2022 seed $s"; return 1; }
    (export FT_CRASH_FLAGS=$R/research/kraken_crash/flags_A1_f15.json FT_BEAR_BTC=$ROOT/user_data/data/kraken_f15/BTC_USDT-15m.feather
     RF f15m_he2s25mxvt_$s $s) || { bad "f15 seed $s"; return 1; }
  done
  say placebos; X seq || { bad seq; return 1; }
  for k in 0 1 2 3 4 5 6 7 8 9; do RF kn_he2s25mxvtp${k}_1m 1 || { bad "placebo $k"; return 1; }; done
  say check; X check || { bad "instrument failed: INCONCLUSIVE, no P&L read"; return 1; }
  say verdict; X verdict || { bad verdict; return 1; }
}
study; rc=$?
say "done (rc $rc)"
F=(research/vol_tilt/out research/vol_tilt/arm_seq*.json research/vol_sizer/sidecar/*MXVT*.jsonl
   NNNC/NNNC_CS_ARO_KN_G03*CHE2S25MXVT{,P[0-9]}{,_f[01][0-9]}{,_s2}.{py,json} evaluation/folds/results_{kn,y22m,f15m}_*mxvt*_seed[12].json)
git add -f -- $F && git commit -q -m "104 volatility tilt: runs, instrument, verdict (VT vs MXVS), rc $rc

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" -- $F
