#!/bin/zsh
# 088 exit post-or-take screen (research/exit_pot/preregistration.json): decisions -> fetch (Kraken public trades) ->
# verify -> features -> instrument check (no savings read on failure) -> screen (only with a committed
# pre-registration) -> commit. CPU only; never touches bots or recorders.
#   nohup zsh research/exit_pot/run_pot.sh >> research/exit_pot/out/run_pot.log 2>&1 &
R=${0:A:h:h:h}    # user_data/strategies
ROOT=${R:h:h}
PY=$ROOT/.venv/bin/python
set -a; . $HOME/.freqtrade_env; set +a
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
rel() { sed -e "s#$R/##g" -e "s#$ROOT/##g" -e "s#$HOME#\$HOME#g"; }   # the log is committed: no home paths
P() { (cd $R && PYTHONPATH=.:evaluation:NNNC $PY -m research.exit_pot.pot "$@" 2>&1 | grep -vE "Warn|qtpylib|INFO|WARNING|utcfromtimestamp" | rel; exit ${pipestatus[1]}); }
cd $R
pgrep -f "run_folds[.]py|run_global[.]sh|run_opt[13][.]sh|run_f15h?[.]sh|run_mx[a-z0-9_]*[.]sh|run_rest[.]sh|research[.]flh" >/dev/null \
  && die "another research job is running"
for s in decisions fetch verify features check; do
  echo "=== $s $(date)"
  P $s || die "$s failed"
done
git log --oneline -- research/exit_pot/preregistration.json | grep -q . || die "pre-registration not committed: no screen"
echo "=== screen $(date)"
P screen || die "screen refused"
O=(research/exit_pot/out research/exit_pot/pot.py research/exit_pot/test_pot.py research/exit_pot/__init__.py research/exit_pot/run_pot.sh)
git add -- $O && git commit -q -m "088 screen: decisions, windows manifest, verify, features, instrument, verdict

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- $O
echo "=== done $(date)"
