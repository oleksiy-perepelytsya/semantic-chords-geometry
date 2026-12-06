#!/usr/bin/env bash
# =============================================================================
# ModelMemory MCP server control script (streamable-http).
#
# The server is detached with setsid+nohup and stdin redirected from /dev/null
# so it survives the launching shell/process group (including agent-shell
# timeouts).  The log and pid file live under the model-memory directory.
#
# Usage:
#   scripts/mcp_server_ctl.sh start
#   scripts/mcp_server_ctl.sh status
#   scripts/mcp_server_ctl.sh stop
#   scripts/mcp_server_ctl.sh restart
#   scripts/mcp_server_ctl.sh logs
#   scripts/mcp_server_ctl.sh url
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${MCP_LOG:-$REPO_ROOT/logs/mcp_server.log}"
PIDFILE="${MCP_PIDFILE:-$REPO_ROOT/cache/mcp_server.pid}"
PORT="${MCP_PORT:-8001}"
HOST="${MCP_HOST:-127.0.0.1}"
PYTHON="${MCP_PYTHON:-python3}"
# Match only this instance: several ModelMemory MCP servers may run (e.g. the
# local :8001 and the public :8002), so the port is part of the identity.
PROC_REGEX="[m]m\\.mcp_server .*--port ${PORT}"

pid() {
  # Trust the live process over a possibly stale/foreign pidfile: the pidfile
  # is shared with other instances if MCP_PIDFILE is not overridden.
  pgrep -f "$PROC_REGEX" | head -1 || true
}

is_listening() {
  ss -ltn 2>/dev/null | grep -Eq "[:.]${PORT}[[:space:]]"
}

cmd_start() {
  local p
  p="$(pid)"
  if [[ -n "$p" ]]; then
    echo "already running (pid $p)"
    return 0
  fi

  mkdir -p "$(dirname "$LOG")" "$(dirname "$PIDFILE")"
  echo "starting ModelMemory MCP on http://$HOST:$PORT/mcp (log: $LOG)"
  (
    cd "$REPO_ROOT" || exit 1
    setsid nohup "$PYTHON" -m mm.mcp_server \
      --transport streamable-http --host "$HOST" --port "$PORT" \
      </dev/null >>"$LOG" 2>&1 &
    disown
  ) >/dev/null 2>&1

  for _ in $(seq 1 30); do
    sleep 1
    p="$(pgrep -f "$PROC_REGEX" | head -1 || true)"
    if [[ -n "$p" ]]; then
      echo "$p" >"$PIDFILE"
    fi
    if is_listening; then
      echo "started (pid ${p:-unknown})"
      return 0
    fi
    if [[ -n "$p" ]] && ! kill -0 "$p" 2>/dev/null; then
      break
    fi
  done

  echo "failed to start; last log lines:" >&2
  tail -40 "$LOG" >&2 || true
  return 1
}

cmd_status() {
  local p
  p="$(pid)"
  if [[ -z "$p" ]]; then
    echo "ModelMemory MCP: DOWN"
    return 1
  fi
  echo "ModelMemory MCP: UP (pid $p)"
  echo "  endpoint:   http://$HOST:$PORT/mcp"
  echo "  listening:  $(if is_listening; then echo yes; else echo no; fi)"
  echo "  log:        $LOG"
  echo "  pidfile:    $PIDFILE"
}

cmd_stop() {
  local p
  p="$(pid)"
  if [[ -z "$p" ]]; then
    echo "not running"
    rm -f "$PIDFILE"
    return 0
  fi
  echo "stopping pid $p ..."
  kill "$p" 2>/dev/null || true
  for _ in $(seq 1 15); do
    if ! kill -0 "$p" 2>/dev/null; then
      rm -f "$PIDFILE"
      echo "stopped"
      return 0
    fi
    sleep 1
  done
  echo "forced stop"
  kill -9 "$p" 2>/dev/null || true
  rm -f "$PIDFILE"
}

cmd_restart() {
  cmd_stop
  cmd_start
}

cmd_url() {
  echo "http://$HOST:$PORT/mcp"
}

cmd_logs() {
  tail -n 100 -f "$LOG"
}

case "${1:-status}" in
  start) cmd_start ;;
  status) cmd_status ;;
  stop) cmd_stop ;;
  restart) cmd_restart ;;
  url) cmd_url ;;
  logs) cmd_logs ;;
  *)
    echo "usage: $0 {start|status|stop|restart|logs|url}" >&2
    exit 2
    ;;
esac
