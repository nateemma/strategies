#!/bin/zsh
# f15 blind fold (research/forward_f15/preregistration.json; user 2026-12-11 "go ahead with f15, that list is fine").
# 1. GPU, one at a time: train cs_aro, g03, g02 f15 models, seeds 1 and 2  2. keys guard  3. CPU strict: picks,
# candidate + comparator runs, share, placebos  4. check (no P&L read on failure)  5. verdict  6. commit.
# Never touches the bots / recorders.
#   nohup zsh research/forward_f15/run_f15.sh >> research/forward_f15/run_f15.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
ROOT=/Users/philprice95/projects/freqtrade
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
RF() {  # $1 run id, $2 seed
  (cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
     --plan user_data/strategies/evaluation/folds/plan_$1.json --seed $2 > /tmp/f15_$1_s$2.log 2>&1)
  local rc=$?
  grep -E "DONE|failed|zero_trade|\*\*\*" /tmp/f15_$1_s$2.log
  [ $rc -eq 0 ] || { echo "   run_folds rc=$rc; tail:"; tail -20 /tmp/f15_$1_s$2.log; }
  return $rc
}
G() { (cd $R && PYTHONPATH=.:evaluation $PY -m research.forward_f15.f15 "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|Recall|Summary|=====|CONCERN"; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|test_strat[.]sh|research[.]flh|research[.]model_check|run_g03_tree[.]sh" >/dev/null && die "another research job is running"

echo "=== train f15 models (GPU) $(date)"; sysctl vm.swapusage
unset FT_MLX_DEVICE FT_MODEL_EVAL_STRICT
for l in cs_aro g03 g02; do for s in 1 2; do RF f15_${l}_tr $s || die "train $l seed $s"; done; done
G keys || die "model keys / missing models"

export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
echo "=== picks $(date)"
for l in cs_aro g03 g02; do for s in 1 2; do G pick $l $s || die "pick $l $s"; done; done
echo "=== candidate + comparator runs $(date)"
for l in cs_aro all3k g03 g02; do RF f15_${l}_1 1 || die "$l seed 1"; RF f15_${l}_2 2 || die "$l seed 2"; done
RF f15_w_free 1 || die "w_free"
G share 1 || die "share 1"
G share 2 || die "share 2"
echo "=== placebos $(date)"
for s in 1 2; do for k in 01 02 03 04 05 06 07 08 09 10; do RF f15_g03_pl$k $s || die "placebo $k seed $s"; done; done

echo "=== check $(date)"
G check || die "instrument failed -- INCONCLUSIVE, no P&L read (research/forward_f15/out/instrument.json)"
echo "=== verdict $(date)"
G verdict || die "verdict"
O=(research/forward_f15/out NNNC/NNNC_CS_ARO_KN_G03_F15_PL_SHARE.py)
for f in evaluation/folds/plan_f15_*.json evaluation/folds/results_f15_*_seed[12].json; do [ -f $f ] && O+=($f); done
git add -f -- $O && git commit -q -m "f15 blind fold: picks, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"; sysctl vm.swapusage
