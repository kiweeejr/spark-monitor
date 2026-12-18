#!/usr/bin/env bash
# Spark Monitor helpers, shared by the dashboard's own start.sh/stop.sh and by model scripts.
#
#   source /home/ker/Documents/spark-monitor/monitor.sh
#   monitor_start [standalone]   start the dashboard if it isn't running
#   monitor_stop [PORT ...]      called by model stop scripts (see rules below)
#   monitor_stop_now             stop the dashboard unconditionally
#   monitor_status               print whether it is running
#
# Who started the dashboard is recorded in monitor.owner:
#   standalone  -> started with spark-monitor/start.sh. Model stop scripts never stop it;
#                  only spark-monitor/stop.sh does.
#   model       -> started by a model's start script. A model stop script stops it when no
#                  other model is still being served.
# Overrides: MONITOR_PORT (default 9000), MONITOR_ARGS (extra flags), KEEP_MONITOR=1, STOP_MONITOR=1

MONITOR_DIR="${MONITOR_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MONITOR_PORT="${MONITOR_PORT:-9000}"
MONITOR_PIDFILE="$MONITOR_DIR/monitor.pid"
MONITOR_OWNERFILE="$MONITOR_DIR/monitor.owner"

_monitor_log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

_monitor_url() { echo "http://$(hostname -I 2>/dev/null | awk '{print $1}'):$MONITOR_PORT"; }

_monitor_healthy() { curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$MONITOR_PORT/healthz"; }

# PID of the running dashboard, or nothing
_monitor_pid() {
    local pid=""
    [[ -f "$MONITOR_PIDFILE" ]] && pid=$(<"$MONITOR_PIDFILE")
    if [[ -n "$pid" ]] && grep -qa spark_monitor.py "/proc/$pid/cmdline" 2>/dev/null; then
        echo "$pid"
        return 0
    fi
    pgrep -f "spark_monitor.py.*--port $MONITOR_PORT" | head -n1 || true
}

monitor_status() {
    local pid
    pid=$(_monitor_pid)
    if [[ -n "$pid" ]]; then
        _monitor_log "Spark Monitor is running (pid $pid, started by: $(cat "$MONITOR_OWNERFILE" 2>/dev/null || echo unknown))."
        _monitor_log "Dashboard: $(_monitor_url)"
    else
        _monitor_log "Spark Monitor is not running."
    fi
}

monitor_start() {
    local owner="${1:-model}" pid
    if [[ ! -f "$MONITOR_DIR/spark_monitor.py" ]]; then
        _monitor_log "Spark Monitor not found at $MONITOR_DIR (skipping dashboard)."
        return 0
    fi
    if systemctl is-active --quiet spark-monitor 2>/dev/null; then
        _monitor_log "Spark Monitor is running as a system service."
        _monitor_log "Dashboard: $(_monitor_url)"
        return 0
    fi
    pid=$(_monitor_pid)
    if [[ -n "$pid" ]]; then
        # Starting it by hand takes ownership, so model scripts will leave it running
        [[ "$owner" == standalone ]] && echo standalone > "$MONITOR_OWNERFILE"
        _monitor_log "Spark Monitor already running on port $MONITOR_PORT (pid $pid)."
    else
        # shellcheck disable=SC2086
        nohup python3 "$MONITOR_DIR/spark_monitor.py" ${MONITOR_ARGS:-} --port "$MONITOR_PORT" \
            >> "$MONITOR_DIR/monitor.log" 2>&1 < /dev/null &
        echo $! > "$MONITOR_PIDFILE"
        echo "$owner" > "$MONITOR_OWNERFILE"
        for _ in {1..20}; do
            _monitor_healthy && break
            if ! kill -0 "$(<"$MONITOR_PIDFILE")" 2>/dev/null; then
                _monitor_log "Spark Monitor failed to start. Check: tail -n 30 $MONITOR_DIR/monitor.log"
                rm -f "$MONITOR_PIDFILE" "$MONITOR_OWNERFILE"
                return 0
            fi
            sleep 0.5
        done
        _monitor_log "Spark Monitor started on port $MONITOR_PORT."
    fi
    _monitor_log "Dashboard: $(_monitor_url)"
}

monitor_stop_now() {
    local pid
    pid=$(_monitor_pid)
    if [[ -z "$pid" ]]; then
        rm -f "$MONITOR_PIDFILE" "$MONITOR_OWNERFILE"
        _monitor_log "Spark Monitor is not running."
        return 0
    fi
    kill "$pid" 2>/dev/null || true
    for _ in {1..10}; do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
    done
    kill -9 "$pid" 2>/dev/null || true
    rm -f "$MONITOR_PIDFILE" "$MONITOR_OWNERFILE"
    _monitor_log "Spark Monitor stopped (port $MONITOR_PORT)."
}

monitor_stop() {
    # Arguments: the port(s) of the model being stopped; any other model keeps the dashboard alive.
    local pid others="" attempt
    if [[ "${KEEP_MONITOR:-0}" == 1 ]]; then
        _monitor_log "Spark Monitor left running (KEEP_MONITOR=1)."
        return 0
    fi
    if systemctl is-active --quiet spark-monitor 2>/dev/null; then
        _monitor_log "Spark Monitor runs as a system service; leaving it running."
        return 0
    fi
    pid=$(_monitor_pid)
    if [[ -z "$pid" ]]; then
        rm -f "$MONITOR_PIDFILE" "$MONITOR_OWNERFILE"
        return 0
    fi
    if [[ "${STOP_MONITOR:-0}" != 1 && "$(cat "$MONITOR_OWNERFILE" 2>/dev/null)" == standalone ]]; then
        _monitor_log "Spark Monitor left running (started standalone; stop it with spark-monitor/stop.sh)."
        return 0
    fi
    if [[ "${STOP_MONITOR:-0}" != 1 ]]; then
        # The dashboard drops a stopped model after a few seconds; re-check for up to ~12s.
        for attempt in 1 2 3 4 5; do
            others=$(curl -s --max-time 3 "http://127.0.0.1:$MONITOR_PORT/api/live" | python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
mine = {int(p) for p in sys.argv[1:] if p.isdigit()}
print(", ".join(m["name"] for m in data.get("models", []) if m.get("port") not in mine))
' "$@" 2>/dev/null || true)
            [[ -z "$others" || "$attempt" == 5 ]] && break
            sleep 3
        done
        if [[ -n "$others" ]]; then
            _monitor_log "Spark Monitor left running on port $MONITOR_PORT (still serving: $others)."
            return 0
        fi
    fi
    monitor_stop_now
}
