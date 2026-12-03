#!/bin/zsh
# 076: waits for the option-trade download (research.option_flow.fetch), then dataset -> screen -> report -> commit.
# CPU / network only (no GPU). Lives outside research/flh/.
#   nohup zsh research/option_flow/run_after_fetch.sh >> research/option_flow/run.log 2>&1 &
R=${0:A:h:h:h}
PY=$R/../../.venv/bin/python
cd $R
export PYTHONPATH=.:evaluation
echo "=== waiting for the download $(date)"
while pgrep -f "option_flow[.]fetch" > /dev/null; do sleep 120; done
tail -2 research/option_flow/fetch.log
echo "=== dataset $(date)"
$PY -m research.option_flow.dataset --truncation 20 || { echo "*** dataset / truncation failed $(date)"; exit 1; }
echo "=== screen $(date)"
$PY -m research.option_flow.screen > /dev/null || { echo "*** screen refused or INSTRUMENT_FAILED $(date)"; }
$PY -m research.option_flow.report || exit 1
O=(research/option_flow/results/screen.json research/option_flow/results/truncation.json research/option_flow/report.md)
git add -- $O && git commit -q -m "076 option-flow screen: result (descriptive, free window 2024-12..2026-09)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
