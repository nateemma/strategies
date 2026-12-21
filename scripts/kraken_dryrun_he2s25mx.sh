#!/bin/zsh
# kraken_dryrun_he2s25mx.sh — 091 PROPOSED second Kraken dry-run bot for the HE2+S25+MX book (NOT started by
# research; starting it is the owner's decision, see research/live_path/RUNBOOK.md).
#
#   zsh user_data/strategies/scripts/kraken_dryrun_he2s25mx.sh start|stop|status   # from anywhere
#
# Runs BESIDE the g03 dry-run (8082), the momentum dry-run (8080) and the live NNNC bot (8081):
# config_kraken_dryrun_he2s25mx.json (port 8083),
# its own database, log and pid file. FT_MODEL_EVAL_STRICT=1 makes a missing model fatal instead of training live.
# `stop` signals ONLY the pid in its own pid file, after checking its command line names config_kraken_dryrun_he2s25mx.json.
set -u
cd "$(dirname "$0")/../../.."   # -> repo root
[ -f "$HOME/.freqtrade_env" ] && { set -a; . "$HOME/.freqtrade_env"; set +a; }

CONFIG=user_data/strategies/config/config_kraken_dryrun_he2s25mx.json
CLASS=NNNC_CS_ARO_KN_G03_CHE2S25MX
DB=tradesv3.kraken_dryrun_he2s25mx.sqlite
PIDFILE=user_data/logs/kraken_dryrun_he2s25mx.pid
LOG=user_data/logs/kraken_dryrun_he2s25mx.log

own_pid() {
  [ -f "$PIDFILE" ] || return 1
  local pid=$(cat "$PIDFILE")
  ps -p "$pid" -o command= 2>/dev/null | grep -q "config_kraken_dryrun_he2s25mx.json" || return 1
  echo "$pid"
}

case "${1:-}" in
  start)
    own_pid >/dev/null && { echo "already running pid $(own_pid)"; exit 0; }
    mkdir -p user_data/logs
    FT_MODEL_EVAL_STRICT=1 nohup .venv/bin/freqtrade trade --dry-run \
      -c "$CONFIG" --db-url "sqlite:///$DB" \
      --strategy-path user_data/strategies/NNNC -s "$CLASS" \
      --logfile "$LOG" > user_data/logs/kraken_dryrun_he2s25mx.stdout 2>&1 &
    echo $! > "$PIDFILE"
    echo "started $CLASS pid $(cat "$PIDFILE") port 8083 db $DB log $LOG"
    ;;
  stop)
    pid=$(own_pid) || { echo "not running"; exit 0; }
    kill "$pid" && echo "stopped pid $pid"
    ;;
  status)
    if pid=$(own_pid); then
      echo "running pid $pid"
      curl -s -o /dev/null -w "api 8083: HTTP %{http_code}\n" http://127.0.0.1:8083/api/v1/ping || true
    else
      echo "not running"
    fi
    ;;
  *)
    echo "usage: kraken_dryrun_he2s25mx.sh start|stop|status" >&2; exit 2
    ;;
esac
