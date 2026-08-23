#!/usr/bin/env bash
#
# install.sh — Install ML-IDS systemd service on a Raspberry Pi.
#
# Assumes the project has already been copied to /home/pi/ml-ids/
# and a venv has been created with dependencies installed.
# For full provisioning from scratch, use setup_pi.sh instead.
#
# Usage:
#   sudo bash deploy/install.sh
#
set -euo pipefail

PROJECT_DIR="/home/pi/ml-ids"
SERVICE_NAME="ml-ids"
LOG_DIR="/var/log/ml-ids"
SERVICE_FILE="deploy/${SERVICE_NAME}.service"
SYSTEMD_DIR="/etc/systemd/system"

echo "=== ML-IDS systemd installer ==="

# Check we're running from the project root
if [[ ! -f "$SERVICE_FILE" ]]; then
    echo "ERROR: Run this script from the project root directory."
    echo "  cd /home/pi/ml-ids && sudo bash deploy/install.sh"
    exit 1
fi

# Validate project directory
if [[ ! -d "$PROJECT_DIR" ]]; then
    echo "ERROR: Project directory not found: $PROJECT_DIR"
    exit 1
fi
if [[ ! -f "$PROJECT_DIR/.venv/bin/python" ]]; then
    echo "ERROR: Python venv not found at $PROJECT_DIR/.venv"
    echo "  Run setup_pi.sh first, or create venv:"
    echo "  python3 -m venv .venv && .venv/bin/pip install '.[pi]'"
    exit 1
fi
if [[ ! -f "$PROJECT_DIR/models/nfstream/lgbm_ids.pkl" ]]; then
    echo "ERROR: Model artifacts not found at models/nfstream/"
    exit 1
fi

# Create log directory
echo "Creating $LOG_DIR ..."
mkdir -p "$LOG_DIR"
chown pi:pi "$LOG_DIR" 2>/dev/null || true
chmod 755 "$LOG_DIR"

# Install systemd unit
echo "Installing systemd service: $SERVICE_NAME"
cp "$SERVICE_FILE" "$SYSTEMD_DIR/${SERVICE_NAME}.service"
systemctl daemon-reload

# Enable and start
systemctl enable "$SERVICE_NAME"
systemctl restart "$SERVICE_NAME"

echo ""
echo "=== Installation complete ==="
echo "Check status:  systemctl status $SERVICE_NAME"
echo "View logs:     journalctl -u $SERVICE_NAME -f"
echo "Alert log:     $LOG_DIR/alerts.jsonl"
