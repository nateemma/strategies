#!/bin/zsh
# 082 2022 check (research/kraken_hold/preregistration_y22.json; preregistration.json amendments 1 and 2).
# 1. GPU, one at a time: train Kraken g03 on 2023-01-02..2026-09-07, seeds 1 and 2  2. keys  3. CPU strict: picks,
# 2022 books g03/H/HB/HD, HB/HD on f00-f14  4. check (no P&L read on failure)  5. verdict  6. commit.
# Never touches the bots / recorders.
#   nohup zsh research/kraken_hold/run_y22.sh >> research/kraken_hold/run_y22.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies (script lives in research/kraken_hold/)
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/y22_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\* [^TW]" /tmp/y22_$1_s$2.log | rel
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/y22_$1_s$2.log | rel; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.kraken_hold.y22 "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN|\*\*\*" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_m1[.]sh|run_mk[.]sh|run_timing[.]sh|run_hold[.]sh|run_f15[.]sh|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"

echo "=== train 2022-check models (GPU) $(date)"; sysctl vm.swapusage | rel
unset FT_MLX_DEVICE FT_MODEL_EVAL_STRICT
RF y22_g03_tr 1 || die "train seed 1"
RF y22_g03_tr 2 || die "train seed 2"
G keys || die "model keys / missing models"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
echo "=== picks $(date)"
G pick 1 || die "pick 1"; G pick 2 || die "pick 2"
echo "=== 2022 books $(date)"
for l in g03 h hb hd; do RF y22_${l}_1 1 || die "$l seed 1"; RF y22_${l}_2 2 || die "$l seed 2"; done
echo "=== HB, HD on f00-f14 $(date)"
for l in chb chd; do RF kn_$l 1 || die "$l seed 1"; RF kn_${l}_2 2 || die "$l seed 2"; done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/kraken_hold/out_y22/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/kraken_hold/out_y22 research/kraken_hold/run_y22.log)
for f in evaluation/folds/plan_y22_*.json evaluation/folds/results_y22_*_seed[12].json evaluation/folds/results_kn_ch[bd]*_seed[12].json; do
  [ -f $f ] && O+=($f)
done
git add -f -- $O && git commit -q -m "082 2022 check: Kraken g03 / H / HB / HD in 2022, HB / HD on f00-f14, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage | rel
