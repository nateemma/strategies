#!/bin/zsh
# 073 g03 confirmation (research/venue_kraken/preregistration_g03_confirm.json; user 2026-12-08 "yes: 1, 3, 6").
# 1. 10 placebos on the g03 seed-1 models (CPU)  2. train seed 2 of g03 and g02 (GPU, one at a time)
# 3. pick2 (seed-2 agree thresholds)  4. seed-2 runs  5. share 2 -> 10 placebos on the g03 seed-2 models
# 6. check (no P&L read on failure)  7. verdict  8. commit. Never touches the bots / recorders.
#   nohup zsh research/venue_kraken/run_g03_confirm.sh >> research/venue_kraken/run_g03_confirm.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/g03c_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\*" /tmp/g03c_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/g03c_$1_s$2.log; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.venue_kraken.g03_confirm "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING"; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|test_strat[.]sh|research[.]flh|research[.]model_check" >/dev/null && die "another research job is running"

echo "=== placebos seed 1 (CPU) $(date)"
export FT_MLX_DEVICE=cpu
for k in 01 02 03 04 05 06 07 08 09 10; do RF kn_g03_pl$k 1 || die "placebo $k seed 1"; done
unset FT_MLX_DEVICE

echo "=== train seed 2 (GPU) $(date)"; sysctl vm.swapusage
RF kn_cs_aro_g03r2tr 2 || die "train g03 seed 2"
RF kn_cs_aro_r2tr 2 || die "train g02 seed 2"

echo "=== pick2 $(date)"
export FT_MLX_DEVICE=cpu
G pick2 || die "pick2"
echo "=== seed-2 runs $(date)"
RF kn_cs_aro_g03r2 2 || die "g03 seed 2 run"
RF kn_cs_aro_r2 2 || die "g02 seed 2 run"
G share 2 || die "share 2"
G models2 || die "seed-2 models missing; placebos would train"
echo "=== placebos seed 2 (CPU) $(date)"
for k in 01 02 03 04 05 06 07 08 09 10; do RF kn_g03_pl$k 2 || die "placebo $k seed 2"; done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/venue_kraken/g03_confirm/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/venue_kraken/g03_confirm NNNC/NNNC_CS_ARO_KN_G03_PL_SHARE.py
   evaluation/folds/plan_kn_cs_aro_r2.json evaluation/folds/plan_kn_cs_aro_g03r2.json)
for f in evaluation/folds/results_kn_cs_aro_r2_seed2.json evaluation/folds/results_kn_cs_aro_g03r2_seed2.json \
         evaluation/folds/results_kn_g03_pl*_seed[12].json; do [ -f $f ] && O+=($f); done
git add -f -- $O && git commit -q -m "073 g03 confirmation: seed 2 + placebos -- instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
