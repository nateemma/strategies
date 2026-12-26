#!/bin/zsh
# 106 short side, step 1: instrument check, then the verdict (refused if the check fails)
cd "${0:A:h}/../.."
set -a; . $HOME/.freqtrade_env; set +a
export PYTHONPATH=.:evaluation:NNNC:utils
PY=../../.venv/bin/python
$PY -W ignore -m research.short_side.ss check > research/short_side/out/check.log 2>&1 || { echo "*** instrument failed -- no P&L read"; exit 1; }
echo "instrument PASS"
$PY -W ignore -m research.short_side.ss workers || { echo "*** worker test failed -- no P&L read"; exit 1; }
$PY -W ignore -m research.short_side.ss verdict || { echo "*** verdict step failed"; exit 1; }
