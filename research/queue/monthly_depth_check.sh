#!/bin/zsh
# Monthly live-depth agreement check (memory: project_reminder_live_depth_check; 053/054). User 2026-12-08 approved
# the December run incl. the UM bookDepth download ("yes: 1"). Cron fires on the 14th; this script only runs once per
# month (marker) and only from 2026-12-14. Waits until no freqtrade research job is running (fetch refuses otherwise).
# Steps: EXT_LAST -> today-2 (archive lag) in research/depth_gate/common.py; fetch --extend; drop the um_bars cache;
# features --forward-only; live_agreement; sizer --forward; commit. The 068 forward look is done by hand.
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=$R/../../.venv/bin/python
cd $R
set -a; . $HOME/.freqtrade_env; set +a
MONTH=$(date +%Y-%m); MARK=research/depth_gate/results/.monthly_done_$MONTH
[ "$(date +%Y%m%d)" -lt 20261214 ] && exit 0
[ -f $MARK ] && exit 0
echo "=== monthly depth check $MONTH $(date)"
while pgrep -f "run_folds[.]py|test_strat[.]sh|research[.]flh|research[.]model_check|freqtrade backtesting" >/dev/null; do
  echo "   research job running; waiting $(date)"; sleep 900; done
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
LAST=$(date -v-2d +%Y,%-m,%-d | sed 's/,/, /g')
sed -i '' -E "s/^(EXT_FIRST, EXT_LAST = date\(2026, 9, 8\), date\()[0-9, ]+(\).*)$/\1$LAST\2/" research/depth_gate/common.py
grep -n "^EXT_FIRST" research/depth_gate/common.py
export PYTHONPATH=.:evaluation
$PY -m research.depth_gate.fetch --extend 2>&1 | tail -15 || die fetch
rm -f research/depth_gate/results/um_bars.feather
$PY -m research.depth_gate.features --forward-only 2>&1 | tail -5 || die features
$PY -m research.depth_gate.live_agreement 2>&1 | grep -v Warn | tail -40 || die live_agreement
$PY -m research.depth_gate.sizer --forward 2>&1 | grep -v Warn | tail -15 || die "sizer forward"
O=(research/depth_gate/common.py research/depth_gate/results/live_agreement.json research/depth_gate/results/sizer_forward.json)
git add -- $O && git commit -q -m "053/054 monthly live-depth check $MONTH (EXT_LAST -> $LAST)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
touch $MARK
echo "=== done $(date)"
