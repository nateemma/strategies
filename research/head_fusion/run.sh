#!/bin/zsh
# 074 head fusion screen (preregistration.json): capture -> fit per (model, fold), then judge, then commit.
# CPU only (MLX on cpu, existing models, never trains NNMT2) beside the GPU queue; waits while system free memory < 25%.
#   nohup zsh research/head_fusion/run.sh >> research/head_fusion/run.log 2>&1 &
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=/Users/philprice95/projects/freqtrade/.venv/bin/python
cd $R
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu OMP_NUM_THREADS=4 PYTHONPATH=.:evaluation
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
memwait() { while [ $(memory_pressure | awk -F': ' '/free percentage/ {gsub("%","",$2); print $2}') -lt 25 ]; do echo "   low memory, waiting $(date)"; sleep 300; done; }
echo "=== 074 head fusion $(date)"
for m in mt2drs mt2d; do
  for i in {2..14}; do
    f=f$(printf %02d $i)
    if ! grep -q '"pass": true' research/head_fusion/capture/${m}_$f.json 2>/dev/null; then
      memwait
      $PY research/head_fusion/capture.py --model $m --fold $f > /tmp/claude_hf_${m}_$f.log 2>&1
      rc=$?; tail -1 /tmp/claude_hf_${m}_$f.log | cut -c1-400
      [ $rc -eq 0 ] || die "capture $m $f rc=$rc (log /tmp/claude_hf_${m}_$f.log)"
    fi
    $PY research/head_fusion/screen.py fit --model $m --fold $f 2>&1 | tail -1 | cut -c1-300
    [ ${pipestatus[1]} -eq 0 ] || die "fit $m $f"
  done
done
$PY research/head_fusion/screen.py judge; rc=$?
O=(research/head_fusion/capture research/head_fusion/fits research/head_fusion/instrument.json)
[ $rc -eq 0 ] && O+=(research/head_fusion/result.json research/head_fusion/result.md)
git add -- $O && git commit -q -m "074 head fusion: screen $([ $rc -eq 0 ] && echo result || echo "instrument FAILED (INCONCLUSIVE)")

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done rc=$rc $(date)"
