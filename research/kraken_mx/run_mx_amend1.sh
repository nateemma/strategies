#!/bin/zsh
# 086 amendment 1: re-run the f15 MX runs with the f15 crash flags + BTC (as run_f15h.sh), then check (now with stake and
# hold checks on every book), verdict, commit.
#   nohup zsh research/kraken_mx/run_mx_amend1.sh >> research/kraken_mx/out/run_mx.log 2>&1 &
R=${0:A:h:h:h}
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }
M() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.kraken_mx.mx $1 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
echo "=== amendment 1: f15 re-runs $(date)"
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
export FT_CRASH_FLAGS=$R/research/kraken_crash/flags_A1_f15.json FT_BEAR_BTC=$ROOT/user_data/data/kraken_f15/BTC_USDT-15m.feather
for s in 1 2; do
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_f15m_he2s25mx_$s.json --seed $s > /tmp/mx_f15_$s.log 2>&1) || die "f15 seed $s"
  grep -E "DONE|failed|zero_trade" /tmp/mx_f15_$s.log | rel
done
unset FT_CRASH_FLAGS FT_BEAR_BTC
echo "=== check $(date)"
M check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_mx/out/instrument.json)"
echo "=== verdict $(date)"
M verdict || die "verdict"
O=(research/kraken_mx/out research/kraken_mx/sidecar research/kraken_mx/mx.py research/kraken_mx/preregistration.json research/kraken_mx/run_mx_amend1.sh)
for f in evaluation/folds/results_f15m_he2s25mx_*_seed[12].json; do [ -e $f ] && O+=($f); done
git add -f -- $O && git commit -q -m "086 amendment 1: f15 re-run with f15 crash flags + BTC; stake and hold checks on every book

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
