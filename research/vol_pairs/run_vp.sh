#!/bin/zsh
# 107: train the wide models (GPU, one at a time), pick thresholds, run the books (CPU inference), check, verdict. Resumable.
cd "${0:A:h}/../.."
set -a; . $HOME/.freqtrade_env; set +a
export PYTHONPATH=.:evaluation:NNNC
VP() { ../../.venv/bin/python -W ignore -m research.vol_pairs.vp "$@" 2>&1 | grep -vE "INFO|WARNING|Warn|qtpylib"; return ${pipestatus[1]}; }
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
echo "=== train $(date)"
VP train 1 f14 || die "train f14 seed 1"           # the largest fold first
sysctl vm.swapusage
VP train 1 || die "train seed 1"
VP train 2 || die "train seed 2"
export FT_MLX_DEVICE=cpu
for s in 1 2; do
  echo "=== seed $s thresholds and books $(date)"
  VP pick $s || die "pick $s"
  VP run $s || die "run $s"
done
echo "=== check $(date)"
VP check || die "instrument failed, no P&L read"
VP verdict || die "verdict"
echo "=== done $(date)"
