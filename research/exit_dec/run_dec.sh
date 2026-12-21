#!/bin/zsh
# 090 exit-decision screen (research/exit_dec/preregistration.json): labels from 089 -> facts -> instrument (no gains
# read on failure) -> screen (refuses unless the pre-registration is committed and clean) -> commit. CPU only, no
# backtests, never touches bots.
#   nohup zsh research/exit_dec/run_dec.sh >> research/exit_dec/out/run_dec.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
X() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.exit_dec.dec $1 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_xb[.]sh|run_mx[a-z0-9_]*[.]sh|run_pot[.]sh|research[.]flh" >/dev/null && die "another research job is running"
echo "=== tests $(date)"
(PYTHONPATH=.:evaluation:NNNC $PY -m pytest -q research/exit_dec/test_dec.py 2>&1 | tail -1) || die "tests"
for c in labels features; do echo "=== $c $(date)"; X $c || die "$c"; done
echo "=== check $(date)"
X check || die "instrument failed -- INCONCLUSIVE, no gains read (research/exit_dec/out/instrument.json)"
echo "=== screen $(date)"
X screen || die "screen"
O=(research/exit_dec specs/090-exit-decision-models)
git add -- $O && git commit -q -m "090 exit-decision screen: labels, facts, instrument, screen

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
