#!/usr/bin/env bash
# Stop Spark Monitor, whoever started it. Your models keep running.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/monitor.sh"
if systemctl is-active --quiet spark-monitor 2>/dev/null; then
    echo "Spark Monitor runs as a system service. Stop it with: sudo systemctl stop spark-monitor"
    exit 0
fi
monitor_stop_now
