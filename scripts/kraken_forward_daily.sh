#!/bin/zsh
# Daily Kraken forward-candle extension (research/venue_kraken/forward.py fetch): public trade history, no keys,
# resumes from each pair's checkpoint, rebuilds fwd15 bars. Skips if a fetch is already running. Cron: 03:20 daily.
R=/Users/philprice95/projects/freqtrade/user_data/strategies
cd $R
if pgrep -f "research.venue_kraken.forward fetch" > /dev/null; then echo "$(date) fetch already running -- skipped"; exit 0; fi
echo "=== $(date) daily forward fetch"
PYTHONPATH=.:evaluation /Users/philprice95/projects/freqtrade/.venv/bin/python -m research.venue_kraken.forward fetch
echo "=== $(date) done rc=$?"
