#!/bin/zsh
# 073 story 2: the 059 label screen on Kraken candles (research/venue_kraken/fld_kraken.py: separate caches/results,
# Kraken datadir). CPU-light (fld runs 2 threads, nice). Starts after run_books.sh. The early verdict is committed
# (explicit path) before the late era is read, as 059's protocol requires. Never touches pids 2661 / 41849.
R=/Users/philprice95/projects/freqtrade/user_data/strategies
PY=/Users/philprice95/projects/freqtrade/.venv/bin/python
. $HOME/.freqtrade_env
export FT_MLX_DEVICE=cpu PYTHONPATH=$R:$R/evaluation
cd $R
SETS=aro24,raw8,raw8_xa,har,har_xa
F() { echo "--- fld $* $(date)"; nice $PY -m research.venue_kraken.fld_kraken "$@" 2>&1 | grep -v -E "Warning|INFO" | tail -15; return ${pipestatus[1]}; }
die() { echo "*** $1 -- stopping $(date)"; exit 1; }
while pgrep -f "venue_kraken/run_books.sh" >/dev/null; do sleep 120; done
echo "=== 059 on Kraken $(date)"
F build --sets $SETS || die build
F controls || die controls
for s in ${(s:,:)SETS}; do F propose --set $s || die "propose $s"; done
F skill --era early --sets $SETS || die "skill early"
F oracle --era early || die "oracle early"
F verdict --era early || die "verdict early"
git add research/fld/results_kraken/verdict_early.json && git commit -q -m "073 story 2: 059 screen on Kraken candles -- early verdict (committed before the late era is read)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- research/fld/results_kraken/verdict_early.json || die "commit early verdict"
F skill --era late --sets $SETS || die "skill late"
F oracle --era late || die "oracle late"
F verdict --era late || die "verdict late"
F report || die report
echo "=== done $(date)"
