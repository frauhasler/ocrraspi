#!/usr/bin/env bash
# ocrraspi installer for Raspberry Pi OS. Idempotent: safe to re-run.
set -euo pipefail

INSTALL_DIR="/opt/ocrraspi"
SERVICE_USER="pi"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "== ocrraspi installer =="

# 1. system packages
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-deu python3-venv python3-pip

# 2. Edge TPU runtime (if not present)
if ! dpkg -s libedgetpu1-std >/dev/null 2>&1; then
  echo "Installing libedgetpu1-std..."
  curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | \
    sudo gpg --dearmor -o /usr/share/keyrings/coral-edgetpu-archive-keyring.gpg
  echo "deb [signed-by=/usr/share/keyrings/coral-edgetpu-archive-keyring.gpg] https://packages.cloud.google.com/apt coral-edgetpu-stable main" | \
    sudo tee /etc/apt/sources.list.d/coral-edgetpu.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y libedgetpu1-std
fi

# 3. copy project
sudo mkdir -p "$INSTALL_DIR"
sudo rsync -a --delete --exclude='.git' --exclude='.venv' "$SRC_DIR"/ "$INSTALL_DIR"/

# 4. venv + python deps
sudo python3 -m venv "$INSTALL_DIR/.venv"
sudo "$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
sudo "$INSTALL_DIR/.venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt"

# 5. systemd service
sudo cp "$INSTALL_DIR/scripts/ocrraspi.service" /etc/systemd/system/ocrraspi.service
sudo systemctl daemon-reload
sudo systemctl enable ocrraspi.service
sudo systemctl restart ocrraspi.service

echo "== done. Health check: =="
sleep 2
curl -s http://localhost:8000/health || echo "(service still starting, check: journalctl -u ocrraspi -f)"
