#!/bin/zsh
# The sandbox's inference, one MLX job at a time and one fold per process (memory cannot build up across folds).
# Run from user_data/strategies. Safe to re-run: finished folds are skipped. Exit 3 from the cache means "more folds remain".
PY=../../.venv/bin/python
run() {
  while true; do
    PYTHONPATH=.:evaluation $PY -m research.rules_sandbox.cache score --one "$@" 2>&1 | grep -E "rows|max \|diff\||Error|error:|Missing|differ"
    rc=${pipestatus[1]}
    [ "$rc" = 3 ] && continue
    [ "$rc" = 0 ] && { echo "DONE $*"; return 0; }
    echo "FAILED $* rc=$rc"; return "$rc"
  done
}
run --source ARO --seed 2 || exit 1
run --source SW_ARO_GATEOFF --seed 1 || exit 1
run --source MT2B --seed 1 --startup || exit 1
run --source MT2B --seed 2 --startup || exit 1
run --source Y22B --seed 1 --startup || exit 1
echo CHAIN_DONE
