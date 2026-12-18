#!/bin/zsh
# 082 option 3 (research/kraken_hold/preregistration.json amendment 4): HE2 with smaller stakes in a BTC bear; 1m, CPU only, existing models.
# arms S50 S25 D50 D25 in 2022 (2022-check models) and on f00-f14; check (no P&L read on failure); verdict; commit.
# Never touches the bots / recorders.
#   nohup zsh research/kraken_hold/run_opt3.sh >> research/kraken_hold/run_opt3.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies (script lives in research/kraken_hold/)
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/o3_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/o3_$1_s$2.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/o3_$1_s$2.log | rel; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.kraken_hold.opt3 "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_m1[.]sh|run_mk[.]sh|run_timing[.]sh|run_hold[.]sh|run_y22[.]sh|run_opt1[.]sh|run_f15[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
G keys || die "model keys"
echo "=== 2022 books, 1m $(date)"
for a in s50 s25 d50 d25; do RF y22m_he2${a}_1 1 || die "$a 2022 seed 1"; RF y22m_he2${a}_2 2 || die "$a 2022 seed 2"; done
echo "=== f00-f14, 1m $(date)"
for a in s50 s25 d50 d25; do RF kn_he2${a}_1m 1 || die "$a seed 1"; RF kn_he2${a}_1m_2 2 || die "$a seed 2"; done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_hold/out_opt3/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_hold/out_opt3 research/kraken_hold/run_opt3.log)
for f in evaluation/folds/plan_y22m_he2[sd]*.json evaluation/folds/results_y22m_he2[sd]*_seed[12].json evaluation/folds/results_kn_he2[sd]*_seed[12].json; do
  [ -f $f ] && O+=($f)
done
git add -f -- $O && git commit -q -m "082 option 3: HE2 with smaller stakes in a BTC bear -- instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
