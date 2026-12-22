#!/bin/zsh
# 096 (volatility stake-up) then 097 (Kraken pair test, step 1). Waits for START (default 2026-12-23 00:05), then runs one
# after the other; a failure in one does not stop the other. Each: keys, runs, instrument (no P&L read on failure),
# verdict, commit of its own files. CPU backtests with existing models; never touches bots.
#   nohup caffeinate -i zsh research/vol_sizer/run_night.sh >> research/vol_sizer/out/run_night.log 2>&1 &
R=${0:A:h:h:h}; ROOT=${R:h:h}; PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
setopt nullglob
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/vs_$1.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/vs_$1.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/vs_$1.log | rel; }
  return $rc
}
X() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
say() { echo "=== $1 $(date)"; }
bad() { echo "*** $1 -- stopping this study $(date)"; return 1; }
VS=research.vol_sizer.vs; PE=research.pair_earn.pe
TRAIL="Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
cd $R; export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1

study_096() {
  say "096 keys"; X $VS keys || { bad keys; return 1; }
  say "096 smoke"; RF kn_mxvssmoke 1 && X $VS smoke || { bad "smoke"; return 1; }
  say "096 arm"
  RF kn_he2s25mxvs_1m 1 && RF kn_he2s25mxvs_1m_2 2 || { bad "arm f00-f14"; return 1; }
  for s in 1 2; do
    RF y22m_he2s25mxvs_$s $s || { bad "2022 seed $s"; return 1; }
    (export FT_CRASH_FLAGS=$R/research/kraken_crash/flags_A1_f15.json FT_BEAR_BTC=$ROOT/user_data/data/kraken_f15/BTC_USDT-15m.feather
     RF f15m_he2s25mxvs_$s $s) || { bad "f15 seed $s"; return 1; }
  done
  say "096 placebos"; X $VS seq || { bad "seq"; return 1; }
  for k in 0 1 2 3 4 5 6 7 8 9; do RF kn_he2s25mxvsp${k}_1m 1 || { bad "placebo $k"; return 1; }; done
  say "096 check"; X $VS check || { bad "instrument failed: INCONCLUSIVE, no P&L read"; return 1; }
  say "096 verdict"; X $VS verdict || { bad verdict; return 1; }
}
study_097() {
  say "097 keys"; X $PE keys || { bad keys; return 1; }
  for s in 1 2; do say "097 seed $s"; X $PE run $s || { bad "seed $s"; return 1; }; done
  say "097 check"; X $PE check || { bad "instrument failed: INCONCLUSIVE, no P&L read"; return 1; }
  say "097 verdict"; X $PE verdict || { bad verdict; return 1; }
}
keep() {  # $1 message; rest: files
  local m=$1; shift
  git add -f -- "$@" && git commit -q -m "$m

$TRAIL" -- "$@"
}

say "queued"
T=$(date -j -f "%Y-%m-%d %H:%M" "${START:-2026-12-23 00:05}" +%s)
while [ $(date +%s) -lt $T ]; do sleep 30; done
while pgrep -f "run_folds[.]py|run_xb[.]sh|run_dec[.]sh|run_mx[a-z0-9_]*[.]sh|run_pot[.]sh|run_arm[.]sh|research[.]flh" >/dev/null; do sleep 60; done
study_096; r96=$?
keep "096 volatility stake-up: runs, instrument, verdict (VS vs MX), rc $r96" research/vol_sizer/{out,sidecar} research/vol_sizer/arm_seq*.json \
  NNNC/NNNC_CS_ARO_KN_G03*CHE2S25MXVS{,P[0-9]}{,_f[01][0-9]}{,_s2}.{py,json} evaluation/folds/results_{kn,y22m,f15m}_*mxvs*_seed[12].json
study_097; r97=$?
keep "097 Kraken pair test step 1: runs, instrument, verdict, rc $r97" research/pair_earn/out research/vol_sizer/out/run_night.log \
  NNNC/NNNC_CS_ARO_KN_G03_CHE2S25U{,_f[01][0-9]}{,_s2}.{py,json}
say "done (096 rc $r96, 097 rc $r97)"
