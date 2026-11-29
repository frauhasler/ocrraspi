#!/usr/bin/env bash
# ocrraspi installer for Raspberry Pi OS. Idempotent: safe to re-run.
set -euo pipefail

INSTALL_DIR="/opt/ocrraspi"
SERVICE_USER="pi"
EDGETPU_HOME="$HOME/.local"           # libedgetpu install prefix (user home, no system install)
EDGETPU_SRC="$HOME/src/libedgetpu"    # source checkout location
EDGETPU_REPO="https://github.com/google-coral/libedgetpu.git"
BAZELISK_URL="https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-arm64"
# libedgetpu is a WORKSPACE-based, unmaintained repo: it does NOT build with
# current Bazel (native rules removed, bzlmod default). Bazel 6.5.0 is the
# last major version that parses these legacy WORKSPACE/BUILD files (issue #13).
PIN_BAZEL_VERSION="6.5.0"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FORCE="${FORCE:-0}"
USE_DOCKER="${USE_DOCKER:-0}"

echo "== ocrraspi installer =="

# 1. system packages (libedgetpu apt package is retired -> built from source below)
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-deu python3-venv python3-pip \
  build-essential cmake git curl ca-certificates zip unzip python3-dev libusb-1.0-0-dev

# 2. Bazel: install bazelisk into $HOME/.local/bin (issue #10)
install_bazelisk() {
  mkdir -p "$HOME/.local/bin"
  if [ -x "$HOME/.local/bin/bazel" ] && [ "$FORCE" != "1" ]; then
    echo "-- bazelisk already installed ($HOME/.local/bin/bazel)"
    return 0
  fi
  echo "-- downloading bazelisk (arm64) ..."
  curl -fsSL "$BAZELISK_URL" -o "$HOME/.local/bin/bazel"
  chmod +x "$HOME/.local/bin/bazel"
  echo "-- bazelisk installed: $(PATH="$HOME/.local/bin:$PATH" bazel version 2>/dev/null | head -n2 | tr '\n' ' ')"
}
install_bazelisk

# 3. build libedgetpu from GitHub source (Raspberry Pi 4, aarch64)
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

  export PATH="$HOME/.local/bin:$PATH"
  # pin the Bazel version the legacy WORKSPACE build needs (issue #13)
  export USE_BAZEL_VERSION="$PIN_BAZEL_VERSION"
  echo "-- using pinned Bazel: $(bazel --version 2>/dev/null || echo 'bazelisk will fetch ' \$PIN_BAZEL_VERSION)"

  # Build strategy (issue #13): the upstream Makefile defaults to --cpu=k8 (x86-64)!
  # On the Pi we MUST pass CPU=aarch64. Native build is the default;
  # the docker path only builds the x86 default loop and is opt-in (USE_DOCKER=1).
  if [ "$USE_DOCKER" = "1" ] && command -v docker >/dev/null 2>&1; then
    echo "-- docker build requested (USE_DOCKER=1): building CPU=aarch64 inside container"
    ( cd "$EDGETPU_SRC" && make DOCKER_CPUS=aarch64 docker-build )
  else
    echo "-- building natively with CPU=aarch64 (this can take a long time)"
    # 'throttled' = standard runtime (libedgetpu-std equivalent), 'direct' = max speed.
    ( cd "$EDGETPU_SRC" && make CPU=aarch64 libedgetpu-direct libedgetpu-throttled )
  fi

  # Makefile copies results to out/<variant>/<cpu>/libedgetpu.so.1.0
  OUT_LIB="$EDGETPU_SRC/out/throttled/aarch64/libedgetpu.so.1.0"
  if [ ! -f "$OUT_LIB" ]; then
    OUT_LIB=$(find "$EDGETPU_SRC/out" -name 'libedgetpu.so*' -type f | head -n1 || true)
  fi
  if [ -z "$OUT_LIB" ]; then
    echo "ERROR: build produced no libedgetpu.so (inspect $EDGETPU_SRC/out)" >&2
    exit 1
  fi
  cp -v "$OUT_LIB" "$EDGETPU_HOME/lib/"

  # verify architecture (issue #13 acceptance criterion)
  FILE_INFO=$(file "$EDGETPU_HOME/lib/libedgetpu.so.1.0")
  echo "-- built library: $FILE_INFO"
  if ! echo "$FILE_INFO" | grep -q 'aarch64\|ARM aarch64\|ARM64'; then
    echo "ERROR: library is not aarch64 - wrong CPU target was used. Aborting." >&2
    exit 1
  fi

  # normalize library name and create version symlinks
  LIB="$EDGETPU_HOME/lib"
  if compgen -G "$LIB/libedgetpu.so.1.0" >/dev/null; then
    ln -sf libedgetpu.so.1.0 "$LIB/libedgetpu.so.1"
    ln -sf libedgetpu.so.1   "$LIB/libedgetpu.so"
  fi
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

# 4. copy project
sudo mkdir -p "$INSTALL_DIR"
sudo rsync -a --delete --exclude='.git' --exclude='.venv' "$SRC_DIR"/ "$INSTALL_DIR"/

# 5. venv + python deps
sudo python3 -m venv "$INSTALL_DIR/.venv"
sudo "$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
sudo "$INSTALL_DIR/.venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt"

# 6. systemd service (unit already points LD_LIBRARY_PATH to $EDGETPU_HOME/lib)
sudo cp "$INSTALL_DIR/scripts/ocrraspi.service" /etc/systemd/system/ocrraspi.service
sudo systemctl daemon-reload
sudo systemctl enable ocrraspi.service
sudo systemctl restart ocrraspi.service

echo "== done. Health check: =="
sleep 2
curl -s http://localhost:8000/health || echo "(service still starting, check: journalctl -u ocrraspi -f)"
