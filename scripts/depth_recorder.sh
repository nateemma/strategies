#!/bin/zsh
# depth_recorder.sh -- the standalone binance.us depth recorder for 070 candidate pairs (research/live_pnl/depth_recorder.py).
#
#   zsh user_data/strategies/scripts/depth_recorder.sh start|stop|status [kraken|kraken_book]   # from anywhere; default binance.us
#
# Public read-only order books; no keys, no trading, no contact with either dry-run bot (pids 2661 / 41849, live1).
# `stop` signals ONLY the pid in its own pid file, after checking its command line names depth_recorder. Never pkills.
set -u
cd "$(dirname "$0")/../../.."   # -> repo root
VENUE=${2:-binanceus}
SUF=$([ "$VENUE" = binanceus ] || echo "_$VENUE")
PIDFILE=user_data/logs/depth_recorder$SUF.pid
LOG=user_data/logs/depth_recorder$SUF.log

own_pid() {
  [ -f "$PIDFILE" ] || return 1
  local pid=$(cat "$PIDFILE")
  local cmd=$(ps -p "$pid" -o command= 2>/dev/null)
  echo "$cmd" | grep -q "research.live_pnl.depth_recorder" || return 1
  if [ "$VENUE" = binanceus ]; then echo "$cmd" | grep -q -- "--venue kraken" && return 1
  else echo "$cmd" | grep -q -- "--venue $VENUE" || return 1; fi
  echo "$pid"
}

case "${1:-status}" in
  start)
    if pid=$(own_pid); then echo "already running (pid $pid)"; exit 0; fi
    mkdir -p user_data/logs
    PYTHONPATH=user_data/strategies nohup .venv/bin/python -m research.live_pnl.depth_recorder --venue "$VENUE" >> "$LOG" 2>&1 &
    echo $! > "$PIDFILE"; sleep 2
    own_pid >/dev/null && echo "started (pid $(cat $PIDFILE)), log $LOG" || { echo "failed to start; see $LOG"; exit 1; } ;;
  stop)
    if pid=$(own_pid); then kill -TERM "$pid" && echo "stopping pid $pid"; else echo "not running"; fi ;;
  status)
    if pid=$(own_pid); then echo "running (pid $pid)"; tail -2 "$LOG"; else echo "not running"; fi ;;
  *) echo "usage: $0 start|stop|status [kraken|kraken_book]"; exit 2 ;;
esac
