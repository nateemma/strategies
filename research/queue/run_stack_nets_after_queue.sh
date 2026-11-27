#!/bin/zsh
# stacking screen (research/stack_nets/preregistration.json): waits until the GPU queue has finished (no m1 rest /
# m1c chain, no flh matrix process), then runs the CPU screen and commits the result. Lives outside research/flh/.
#   nohup zsh research/queue/run_stack_nets_after_queue.sh >> research/stack_nets/run.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=/Users/philprice95/projects/freqtrade/.venv/bin/python
cd $R
echo "=== waiting for the queue $(date)"
while pgrep -f "run_m1_rest[.]sh|run_m1c_after_stage2[.]sh|research[.]flh matrix" > /dev/null; do sleep 600; done
echo "=== queue done; stacking screen $(date)"
PYTHONPATH=.:evaluation $PY -m research.stack_nets.screen || { echo "*** screen failed $(date)"; exit 1; }
git add research/stack_nets/result.json research/stack_nets/result.md
git commit -q -m "stack_nets: stacking screen result

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/stack_nets/result.json research/stack_nets/result.md
echo "=== done $(date)"; sysctl vm.swapusage
