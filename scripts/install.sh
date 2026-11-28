#!/usr/bin/env bash
# ocrraspi installer for Raspberry Pi OS. Idempotent: safe to re-run.
set -euo pipefail

INSTALL_DIR="/opt/ocrraspi"
SERVICE_USER="pi"
EDGETPU_HOME="$HOME/.local"           # libedgetpu install prefix (user home, no system install)
EDGETPU_SRC="$HOME/src/libedgetpu"    # source checkout location
EDGETPU_REPO="https://github.com/google-coral/libedgetpu.git"
BAZELISK_URL="https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-arm64"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FORCE="${FORCE:-0}"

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
  export PATH="$HOME/.local/bin:$PATH"
  echo "-- bazelisk installed: $(bazel version 2>/dev/null | head -n2 | tr '\n' ' ')"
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
    # Native build on the Pi: Bazel (via bazelisk) is the upstream build system.
    echo "-- no docker found, building natively with Bazel (may take a long time)"
    (
      cd "$EDGETPU_SRC"
      # 'standard' (non-max) runtime variant; consult .bazelversion pinned by bazelisk
      bazel build -c opt //edgetpu/native/... || \
      bazel build -c opt --copt=-march=armv8-a //edgetpu/native/...
    ) || {
      echo "WARN: bazel build failed, trying cmake fallback..." >&2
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
        echo "ERROR: both bazel and cmake builds failed." >&2
        echo "Check the output above; upstream builds are run with docker + bazel." >&2
        echo "Install docker and re-run with FORCE=1 for the official build path." >&2
        exit 1
      }
    }
    # collect bazel output if present
    OUT_LIB=$(find "$EDGETPU_SRC/bazel-bin" -name 'libedgetpu.so*' -type f 2>/dev/null | head -n1 || true)
    if [ -n "$OUT_LIB" ]; then
      cp -v "$OUT_LIB" "$EDGETPU_HOME/lib/"
    fi
    if [ ! -e "$EDGETPU_HOME/lib/libedgetpu.so" ]; then
      echo "ERROR: no libedgetpu.so produced in $EDGETPU_HOME/lib" >&2
      exit 1
    fi
  fi

  # normalize library name and create version symlinks if missing
  LIB="$EDGETPU_HOME/lib"
  if compgen -G "$LIB/libedgetpu.so.1.0" >/dev/null; then
    ln -sf libedgetpu.so.1.0 "$LIB/libedgetpu.so.1"
    ln -sf libedgetpu.so.1   "$LIB/libedgetpu.so"
  elif compgen -G "$LIB/libedgetpu.so" >/dev/null && [ ! -L "$LIB/libedgetpu.so" ]; then
    mv "$LIB/libedgetpu.so" "$LIB/libedgetpu.so.1.0"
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
