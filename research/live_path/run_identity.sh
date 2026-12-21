#!/bin/zsh
# 091 SC-003: re-run the HE2+S25+MX folds (seed 1) after the live branches and compare every trade with the
# committed run. CPU only (existing models). Commits its outputs.
#   nohup zsh research/live_path/run_identity.sh >> research/live_path/out/run_identity.log 2>&1 &
setopt nullglob
R=${0:A:h:h:h}; ROOT=${R:h:h}; PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
export FT_MLX_DEVICE=cpu FT_MODEL_EVAL_STRICT=1
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }
echo "=== identity run $(date)"
(cd $ROOT && PYTHONPATH=user_data/strategies $PY user_data/strategies/evaluation/run_folds.py \
   --plan user_data/strategies/evaluation/folds/plan_kn_he2s25mx_1m_id091.json --seed 1 > /tmp/id091.log 2>&1)
rc=$?; grep -E "DONE|failed|zero_trade" /tmp/id091.log | rel
[ $rc -eq 0 ] || { echo "*** run_folds rc=$rc"; tail -20 /tmp/id091.log | rel; exit 1; }
(cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.live_path.identity compare 2>&1 | grep -vE "Warn|qtpylib" | rel)
rc=${pipestatus[1]}
echo "=== compare rc=$rc $(date)"
O=(research/live_path/out evaluation/folds/plan_kn_he2s25mx_1m_id091.json evaluation/folds/results_kn_he2s25mx_1m_id091_seed1.json)
cd $R && git add -f -- $O && git commit -q -m "091 SC-003: backtest identity re-run (rc=$rc)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
