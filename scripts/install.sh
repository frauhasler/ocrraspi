#!/usr/bin/env bash
# ocrraspi installer for Raspberry Pi OS. Idempotent: safe to re-run.
set -euo pipefail

INSTALL_DIR="/opt/ocrraspi"
SERVICE_USER="pi"
EDGETPU_HOME="$HOME/.local"           # libedgetpu install prefix (user home, no system install)
EDGETPU_SRC="$HOME/src/libedgetpu"    # source checkout location
EDGETPU_REPO="https://github.com/google-coral/libedgetpu.git"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FORCE="${FORCE:-0}"

echo "== ocrraspi installer =="

# 1. system packages (libedgetpu apt package is retired -> built from source below)
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-deu python3-venv python3-pip \
  build-essential cmake git libusb-1.0-0-dev ca-certificates curl

# 2. build libedgetpu from GitHub source (Raspberry Pi 4, aarch64)
build_edgetpu() {
  echo "-- libedgetpu: fetching latest source from ${EDGETPU_REPO}"
  if [ ! -d "$EDGETPU_SRC/.git" ]; then
    mkdir -p "$(dirname "$EDGETPU_SRC")"
    git clone --depth=1 "$EDGETPU_REPO" "$EDGETPU_SRC"
  else
    git -C "$EDGETPU_SRC" fetch --depth=1 origin master || true
    git -C "$EDGETPU_SRC" checkout -q FETCH_HEAD 2>/dev/null || \
      git -C "$EDGETPU_SRC" pull --ff-only || true
  fi

  mkdir -p "$EDGETPU_HOME/lib" "$EDGETPU_HOME/include"

  if [ -f "$EDGETPU_HOME/lib/libedgetpu.so.1.0" ] && [ "$FORCE" != "1" ]; then
    echo "-- libedgetpu already built in $EDGETPU_HOME/lib (set FORCE=1 to rebuild)"
    return 0
  fi

  if command -v docker >/dev/null 2>&1; then
    # Official build path: containerized build for the local platform.
    echo "-- building via docker (official libedgetpu build)"
    ( cd "$EDGETPU_SRC" && make )
    OUT_LIB=$(find "$EDGETPU_SRC/out" -name 'libedgetpu.so*' -type f | head -n1 || true)
    if [ -z "$OUT_LIB" ]; then
      echo "ERROR: docker build produced no libedgetpu.so; inspect $EDGETPU_SRC/out" >&2
      exit 1
    fi
    cp -v "$OUT_LIB" "$EDGETPU_HOME/lib/"
  else
    # Fallback: native build on the Pi itself (no docker).
    echo "-- no docker found, building natively (may take several minutes)"
    sudo apt-get install -y flatbuffers-compiler libflatbuffers-dev
    (
      cd "$EDGETPU_SRC"
      rm -rf build && mkdir -p build && cd build
      cmake .. -DCMAKE_BUILD_TYPE=Release \
               -DCMAKE_INSTALL_PREFIX="$EDGETPU_HOME" \
               -DBUILD_SHARED_LIBS=ON
      make -j"$(nproc)"
      make install
    ) || {
      echo "ERROR: native cmake build failed." >&2
      echo "The upstream Makefile expects docker. Install docker and re-run with FORCE=1," >&2
      echo "or follow the manual build instructions in the libedgetpu repository." >&2
      exit 1
    }
  fi

  # normalize library name and create version symlinks if missing
  LIB="$EDGETPU_HOME/lib"
  if compgen -G "$LIB/libedgetpu.so.1.0" >/dev/null; then
    ln -sf libedgetpu.so.1.0 "$LIB/libedgetpu.so.1"
    ln -sf libedgetpu.so.1   "$LIB/libedgetpu.so"
  fi
  echo "-- libedgetpu installed in $LIB (set LD_LIBRARY_PATH accordingly)"

  # udev rule for the USB Coral (system-wide, required for device access)
  if [ -f "$EDGETPU_SRC/udev/99-edgetpu-accelerator.rules" ]; then
    sudo cp "$EDGETPU_SRC/udev/99-edgetpu-accelerator.rules" /etc/udev/rules.d/
    sudo udevadm control --reload-rules && sudo udevadm trigger
  fi
}
build_edgetpu

export LD_LIBRARY_PATH="$EDGETPU_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 3. copy project
sudo mkdir -p "$INSTALL_DIR"
sudo rsync -a --delete --exclude='.git' --exclude='.venv' "$SRC_DIR"/ "$INSTALL_DIR"/

# 4. venv + python deps
sudo python3 -m venv "$INSTALL_DIR/.venv"
sudo "$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
sudo "$INSTALL_DIR/.venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt"

# 5. systemd service (unit already points LD_LIBRARY_PATH to $EDGETPU_HOME/lib)
sudo cp "$INSTALL_DIR/scripts/ocrraspi.service" /etc/systemd/system/ocrraspi.service
sudo systemctl daemon-reload
sudo systemctl enable ocrraspi.service
sudo systemctl restart ocrraspi.service

echo "== done. Health check: =="
sleep 2
curl -s http://localhost:8000/health || echo "(service still starting, check: journalctl -u ocrraspi -f)"
