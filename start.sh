#!/usr/bin/env bash
# Start Spark Monitor on its own (port 9000). Model stop scripts will leave it running.
#   ./start.sh                         -> port 9000
#   MONITOR_PORT=9100 ./start.sh       -> another port
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/monitor.sh"
command -v python3 >/dev/null || { echo "python3 is required." >&2; exit 1; }
monitor_start standalone
