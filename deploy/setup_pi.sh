#!/usr/bin/env bash
#
# setup_pi.sh — One-command provisioning for a fresh Raspberry Pi.
#
# Handles:
#   - OS dependencies (apt)
#   - Project copy to /home/pi/ml-ids/
#   - Python virtual environment + dependencies
#   - Log directory creation
#   - systemd service installation
#   - Quick smoke test (optional)
#
# Usage (run from project root on the Pi):
#   sudo bash deploy/setup_pi.sh
#
set -euo pipefail

PROJECT_DIR="/home/pi/ml-ids"
LOG_DIR="/var/log/ml-ids"
REQUIRED_PYTHON="3.11"

echo "============================================"
echo " ML-IDS Raspberry Pi Setup"
echo "============================================"
echo ""

# ---- OS dependencies ----
echo "[1/6] Installing OS dependencies..."
apt update -qq
apt install -y -qq python3-venv python3-dev libpcap-dev
echo "  Done."

# ---- Copy project ----
echo "[2/6] Copying project to $PROJECT_DIR ..."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

if [[ "$REPO_ROOT" != "$PROJECT_DIR" ]]; then
    mkdir -p "$PROJECT_DIR"
    # Copy everything except .venv and __pycache__
    rsync -a --exclude='.venv' --exclude='__pycache__' --exclude='*.pyc' \
        "$REPO_ROOT/" "$PROJECT_DIR/"
fi
chown -R pi:pi "$PROJECT_DIR" 2>/dev/null || true
echo "  Done."

# ---- Python venv + dependencies ----
echo "[3/7] Creating Python virtual environment..."
cd "$PROJECT_DIR"
if [[ ! -d .venv ]]; then
    python3 -m venv .venv
fi
echo "  Installing Python dependencies..."
# Install core deps + nfstream (pi extra)
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -e ".[pi,simulator]" -q
echo "  Done."

# ---- Simulator setup (pre-built web/dist required) ----
echo "[4/7] Checking simulator artifacts..."
if [[ -d "$PROJECT_DIR/web/dist" ]]; then
    echo "  [OK] web/dist/ found (simulator dashboard ready)"
else
    echo "  [INFO] web/dist/ not found. Build on Mac with: cd web && npm install && npm run build"
    echo "         Then rsync to Pi: rsync -avz web/dist/ pi@<pi-ip>:$PROJECT_DIR/web/dist/"
fi

if [[ -f "$PROJECT_DIR/models/nfstream/simulator_prototypes.json" ]]; then
    echo "  [OK] simulator_prototypes.json found"
else
    echo "  [INFO] Run: uv run python scripts/build_simulator_prototypes.py"
fi

# ---- Log directory ----
echo "[5/7] Creating log directory $LOG_DIR ..."
mkdir -p "$LOG_DIR"
chown pi:pi "$LOG_DIR" 2>/dev/null || true
chmod 755 "$LOG_DIR"
echo "  Done."

# ---- systemd service ----
echo "[6/7] Installing systemd service..."
cp "$PROJECT_DIR/deploy/ml-ids.service" /etc/systemd/system/ml-ids.service
systemctl daemon-reload
systemctl enable ml-ids
echo "  Done."

# ---- Verify ----
echo "[7/7] Verifying installation..."
echo ""

# Check model artifacts
if [[ -f "$PROJECT_DIR/models/nfstream/lgbm_ids.pkl" ]]; then
    echo "  [OK] Model artifacts found"
else
    echo "  [WARN] Model artifacts not found at models/nfstream/"
    echo "         Copy your trained model before starting the service."
fi

# Smoke test: can we import the inference module?
if "$PROJECT_DIR/.venv/bin/python" -c "from src.inference.engine import InferenceEngine; print('  [OK] Inference engine imports')" 2>/dev/null; then
    :
else
    echo "  [WARN] Inference engine import failed. Check dependencies."
fi

# Smoke test: can nfstream import?
if "$PROJECT_DIR/.venv/bin/python" -c "import nfstream; print('  [OK] nfstream available')" 2>/dev/null; then
    :
else
    echo "  [WARN] nfstream import failed. Check libpcap-dev installation."
fi

echo ""
echo "============================================"
echo " Setup complete!"
echo "============================================"
echo ""
echo "Before starting, verify the model is in place:"
echo "  ls $PROJECT_DIR/models/nfstream/"
echo ""
echo "Start the service:"
echo "  sudo systemctl start ml-ids"
echo ""
echo "Check service status:"
echo "  sudo systemctl status ml-ids"
echo ""
echo "Follow logs:"
echo "  journalctl -u ml-ids -f"
echo ""
echo "Alert log:"
echo "  tail -f $LOG_DIR/alerts.jsonl"
