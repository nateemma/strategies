#!/bin/zsh
# 073 Phase B2 evaluations on CPU (preregistration_phaseB.json), beside the GPU queue (m1c). User 2026-12-04: "fix the
# B2 bug and requeue on CPU". The 2026-12-03 chain (run_phase_b2_then_stage2.sh) trained + picked g04, then every
# evaluation died: `${2:+--folds $2}` is ONE word in zsh, so run_folds got "--folds f00,...,f07" as a single unknown
# argument (rc 2). Same construct in venue_kraken/run_phase_b.sh = the 2026-11-29 g03 early-eval failure.
# Backtests with EXISTING models only: refuses to start if any g03/g04 fold model is missing (run_folds would train
# on CPU beside the GPU trainer). FT_MLX_DEVICE=cpu. Waits for >= 35 % free memory before each step.
# Steps as the original chain: g04 early eval -> b2select + commit -> g03, g04 late evals -> b2confirm + commit.
#   nohup zsh research/queue/run_b2_evals_cpu.sh >> research/venue_kraken/run_phase_b.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
memwait() {
  while true; do
    local f=$(memory_pressure | sed -nE 's/.*free percentage: ([0-9]+)%.*/\1/p')
    [ "${f:-0}" -ge 35 ] && return 0
    echo "   memory free ${f}% < 35 %, waiting $(date)"; sleep 300
  done
}
RF() {  # $1 run id, $2 folds, $3 log tag
  memwait
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --folds "$2" > /tmp/phase_b2cpu_$3.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|training on|\*\*\*" /tmp/phase_b2cpu_$3.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail of /tmp/phase_b2cpu_$3.log:"; tail -20 /tmp/phase_b2cpu_$3.log; }
  return $rc
}
commit() { local msg=$1; shift; (cd $R && git add -- "$@" && git commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@"); }

echo "=== B2 evals on CPU $(date)"; sysctl vm.swapusage
(cd $ROOT && PYTHONPATH=user_data/strategies $PY -c '
import json, sys
sys.path[:0] = ["user_data/strategies", "user_data/strategies/evaluation"]
from evaluation.run_folds import fold_has_model
bad = 0
for g in ("g03", "g04"):
    p = json.load(open(f"user_data/strategies/evaluation/folds/plan_kn_cs_aro_{g}.json"))
    miss = [f["fold_id"] for f in p["folds"] if not fold_has_model(f, p["base_strategy"], p["config"], 1)]
    print("  ", g, "missing models:", miss or "none"); bad += len(miss)
sys.exit(1 if bad else 0)' 2>&1 | grep -E "missing|Error") ; [ ${pipestatus[1]} -eq 0 ] || die "a fold model is missing -- would train on CPU"
cd $R
E=f00,f01,f02,f03,f04,f05,f06,f07
L=f08,f09,f10,f11,f12,f13,f14
echo "=== eval early g04 $(date)"
RF kn_cs_aro_g04 $E early_g04 || die "eval early g04"
(PYTHONPATH=.:evaluation $PY -m research.venue_kraken.native b2select 2>&1 | grep -v Warn; exit ${pipestatus[1]}) || die b2select
commit "073 B2: label-threshold early selection, committed before the late folds are evaluated" \
  research/venue_kraken/native_b2_selection.json evaluation/folds/plan_kn_cs_aro_g03.json evaluation/folds/plan_kn_cs_aro_g04.json \
  research/venue_kraken/native_thresholds_kn_cs_aro_g03.json research/venue_kraken/native_thresholds_kn_cs_aro_g04.json \
  || die "commit b2select"
for g in g03 g04; do
  echo "=== eval late $g $(date)"
  RF kn_cs_aro_$g $L late_$g || die "eval late $g"
done
(PYTHONPATH=.:evaluation $PY -m research.venue_kraken.native b2confirm 2>&1 | grep -v Warn; exit ${pipestatus[1]}) || die b2confirm
commit "073 B2: label-threshold late confirmation" research/venue_kraken/native_b2_verdict.json || die "commit b2confirm"
echo "=== done $(date)"; sysctl vm.swapusage
