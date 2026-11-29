#!/usr/bin/env bash
# ocrraspi installer for Raspberry Pi OS. Idempotent: safe to re-run.
# Issue #14: libedgetpu is built via the official Bazel-free "makefile_build"
# path (native, aarch64) - no Bazel, no bazelisk, no docker.
set -euo pipefail

INSTALL_DIR="/opt/ocrraspi"
SERVICE_USER="pi"
EDGETPU_HOME="$HOME/.local"           # libedgetpu install prefix (user home, no system install)
EDGETPU_SRC="$HOME/src/libedgetpu"    # libedgetpu source checkout location
EDGETPU_REPO="https://github.com/google-coral/libedgetpu.git"
TF_SRC="$HOME/src/tensorflow"         # TensorFlow sources required by makefile_build
TF_REPO="https://github.com/tensorflow/tensorflow.git"
# TF 2.16.1, pinned by libedgetpu master (workspace.bzl / .bazelversion era CI)
TF_COMMIT="5bc9d26649cca274750ad3625bd93422617eed4b"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FORCE="${FORCE:-0}"

echo "== ocrraspi installer =="

# 1. system packages (libedgetpu apt package is retired -> built from source below)
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-deu python3-venv python3-pip \
  build-essential cmake git curl ca-certificates zip unzip python3-dev \
  libusb-1.0-0-dev libabsl-dev libflatbuffers-dev flatbuffers-compiler xxd

# 2. build libedgetpu from source via the official makefile_build (issue #14)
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

  # TensorFlow sources at the commit pinned by libedgetpu (shallow, commit-only)
  if [ ! -d "$TF_SRC/.git" ]; then
    echo "-- TensorFlow: fetching commit $TF_COMMIT (shallow)"
    mkdir -p "$TF_SRC"
    git -C "$TF_SRC" init -q
    git -C "$TF_SRC" remote add origin "$TF_REPO"
  fi
  if [ "$(git -C "$TF_SRC" rev-parse HEAD 2>/dev/null || true)" != "$TF_COMMIT" ] || [ "$FORCE" = "1" ]; then
    git -C "$TF_SRC" fetch -q --depth=1 origin "$TF_COMMIT"
    git -C "$TF_SRC" checkout -q FETCH_HEAD
  else
    echo "-- TensorFlow sources already at pinned commit"
  fi

  echo "-- building natively via makefile_build (no Bazel, no docker)"
  (
    cd "$EDGETPU_SRC/makefile_build"
    TFROOT="$TF_SRC" make -j"$(nproc)" libedgetpu-throttled
  )

  # makefile_build output directory is hardcoded to .../k8 regardless of platform
  OUT_LIB="$EDGETPU_SRC/out/throttled/k8/libedgetpu.so.1.0"
  if [ ! -f "$OUT_LIB" ]; then
    echo "ERROR: build produced no $OUT_LIB" >&2
    exit 1
  fi
  cp -v "$OUT_LIB" "$EDGETPU_HOME/lib/"

  # verify architecture (issue #13/#14 acceptance criterion)
  FILE_INFO=$(file "$EDGETPU_HOME/lib/libedgetpu.so.1.0")
  echo "-- built library: $FILE_INFO"
  if ! echo "$FILE_INFO" | grep -qE 'aarch64|ARM64'; then
    echo "ERROR: library is not aarch64 - wrong CPU target was used. Aborting." >&2
    exit 1
  fi

  # normalize library name and create version symlinks
  LIB="$EDGETPU_HOME/lib"
  if compgen -G "$LIB/libedgetpu.so.1.0" >/dev/null; then
    ln -sf libedgetpu.so.1.0 "$LIB/libedgetpu.so.1"
    ln -sf libedgetpu.so.1   "$LIB/libedgetpu.so"
  fi
  # public headers (edgetpu.h, edgetpu_c.h) for development use
  for h in "$EDGETPU_SRC"/tflite/public/edgetpu.h "$EDGETPU_SRC"/tflite/public/edgetpu_c.h; do
    [ -f "$h" ] && cp -v "$h" "$EDGETPU_HOME/include/"
  done
  echo "-- libedgetpu installed in $LIB (set LD_LIBRARY_PATH accordingly)"

  # udev rule for the USB Coral (system-wide, required for device access)
  if [ -f "$EDGETPU_SRC/udev/99-edgetpu-accelerator.rules" ]; then
    sudo cp "$EDGETPU_SRC/udev/99-edgetpu-accelerator.rules" /etc/udev/rules.d/
  elif [ -f "$EDGETPU_SRC/debian/edgetpu-accelerator.rules" ]; then
    sudo cp "$EDGETPU_SRC/debian/edgetpu-accelerator.rules" /etc/udev/rules.d/
  fi
  sudo udevadm control --reload-rules 2>/dev/null || true
  sudo udevadm trigger 2>/dev/null || true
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
