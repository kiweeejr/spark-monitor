#!/usr/bin/env bash
# Install Spark Monitor as a systemd service on a DGX Spark.
#   ./install.sh                 -> port 9000
#   ./install.sh 9100            -> port 9100 instead
#   ./install.sh 9100 --endpoint qwen=http://127.0.0.1:9001   (extra flags are passed through)
set -euo pipefail

PORT="${1:-9000}"
shift || true
EXTRA="$*"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_USER="${SUDO_USER:-$USER}"
PY="$(command -v python3)"

sudo install -d /opt/spark-monitor
sudo install -m 755 "$SRC_DIR/spark_monitor.py" /opt/spark-monitor/spark_monitor.py

sudo tee /etc/systemd/system/spark-monitor.service >/dev/null <<EOF
[Unit]
Description=Spark Monitor dashboard (GPU / CPU / heat / model usage)
After=network-online.target

[Service]
User=$RUN_USER
ExecStart=$PY /opt/spark-monitor/spark_monitor.py --port $PORT $EXTRA
Restart=on-failure
RestartSec=5
Nice=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now spark-monitor
sudo systemctl restart spark-monitor
sleep 2
systemctl --no-pager --lines=3 status spark-monitor || true
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo
echo "Spark Monitor is running:  http://${IP:-localhost}:$PORT"
echo "Logs:      journalctl -u spark-monitor -f"
echo "Uninstall: sudo systemctl disable --now spark-monitor && sudo rm /etc/systemd/system/spark-monitor.service && sudo rm -r /opt/spark-monitor"
