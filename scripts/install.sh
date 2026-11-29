#!/usr/bin/env bash
# ocrraspi installer for Raspberry Pi OS. Idempotent: safe to re-run.
# Issues #9-#14: libedgetpu is built via the official Bazel-free "makefile_build"
# path (native, aarch64) - no Bazel, no bazelisk, no docker.
#
# IMPORTANT version pairing (see issue #14): the makefile_build Makefile expects
# the OLD TensorFlow directory layout (tensorflow/lite/c/common.c). Newer TF
# (>= 2.13) moved those files to tensorflow/lite/core/c/*.cc, so master + TF 2.16
# fails with "No rule to make target .../common.c". We therefore pin:
#   - libedgetpu: tag release-grouper (the release the makefile_build README targets)
#   - TensorFlow: commit a4dfb8d1a71385bd6d122e4f27f86dcebb96712d (TF 2.5.x,
#     the checkout recommended in the upstream makefile_build README)
set -euo pipefail

INSTALL_DIR="/opt/ocrraspi"
SERVICE_USER="pi"
EDGETPU_HOME="$HOME/.local"           # libedgetpu install prefix (user home, no system install)
EDGETPU_SRC="$HOME/src/libedgetpu"    # libedgetpu source checkout location
EDGETPU_REPO="https://github.com/google-coral/libedgetpu.git"
EDGETPU_REF="release-grouper"         # pinned release tag (issue #14)
TF_SRC="$HOME/src/tensorflow"         # TensorFlow sources required by makefile_build
TF_REPO="https://github.com/tensorflow/tensorflow.git"
# TF 2.5.x, as recommended by the upstream makefile_build README (pairs with
# release-grouper; matches libedgetpu workspace.bzl TF 2.5 pin)
TF_COMMIT="a4dfb8d1a71385bd6d122e4f27f86dcebb96712d"
FLATBUFFERS_SRC="$HOME/src/flatbuffers"   # flatbuffers 1.12 headers (matches TF 2.5)
FLATBUFFERS_REF="v1.12.0"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FORCE="${FORCE:-0}"

echo "== ocrraspi installer =="

# long installs should survive SSH drops: recommend tmux/screen if not inside one
if [ -z "${TMUX:-}" ] && [ -z "${STY:-}" ] && command -v tmux >/dev/null 2>&1; then
  echo "HINT: this install can take a long time. Consider running it inside 'tmux'"
  echo "      so an SSH disconnect cannot abort it (see README: Quick start)."
fi

# 1. system packages (libedgetpu apt package is retired -> built from source below)
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-deu python3-venv python3-pip \
  build-essential cmake git curl ca-certificates zip unzip python3-dev \
  libusb-1.0-0-dev libabsl-dev libflatbuffers-dev flatbuffers-compiler xxd

# 2. build libedgetpu from source via the official makefile_build (issues #9-#14)
build_edgetpu() {
  echo "-- libedgetpu: fetching source (${EDGETPU_REF}) from ${EDGETPU_REPO}"
  if [ ! -d "$EDGETPU_SRC/.git" ]; then
    mkdir -p "$(dirname "$EDGETPU_SRC")"
    git clone --depth=1 --branch "$EDGETPU_REF" "$EDGETPU_REPO" "$EDGETPU_SRC"
  else
    git -C "$EDGETPU_SRC" fetch --depth=1 origin "$EDGETPU_REF" || true
    git -C "$EDGETPU_SRC" checkout -q FETCH_HEAD 2>/dev/null || \
      git -C "$EDGETPU_SRC" checkout -q "$EDGETPU_REF" || true
  fi

  mkdir -p "$EDGETPU_HOME/lib" "$EDGETPU_HOME/include"

  if [ -f "$EDGETPU_HOME/lib/libedgetpu.so.1.0" ] && [ "$FORCE" != "1" ]; then
    echo "-- libedgetpu already built in $EDGETPU_HOME/lib (set FORCE=1 to rebuild)"
    return 0
  fi

  # TensorFlow sources at the pinned commit (shallow, commit only)
  if [ ! -d "$TF_SRC/.git" ]; then
    echo "-- TensorFlow: fetching commit $TF_COMMIT (shallow)"
    mkdir -p "$TF_SRC"
    git -C "$TF_SRC" init -q
    git -C "$TF_SRC" remote add origin "$TF_REPO"
  fi
  if [ "$(git -C "$TF_SRC" rev-parse HEAD 2>/dev/null || true)" != "$TF_COMMIT" ] || [ "$FORCE" = "1" ]; then
    git -C "$TF_SRC" fetch -q --depth=1 origin "$TF_COMMIT"
    git -C "$TF_SRC" checkout -q FETCH_HEAD
    # sanity: the file the makefile_build expects must exist
    if [ ! -f "$TF_SRC/tensorflow/lite/c/common.c" ]; then
      echo "ERROR: $TF_SRC/tensorflow/lite/c/common.c not found - wrong TF commit?" >&2
      exit 1
    fi
  else
    echo "-- TensorFlow sources already at pinned commit"
  fi

  # flatbuffers 1.12 headers: TF 2.5's generated schema code uses the 1.x API
  # (2-arg VerifyField); the system flatbuffers on bookworm (2.0.8) is
  # incompatible. Header-only checkout, linked lib stays the system one.
  if [ ! -d "$FLATBUFFERS_SRC/include/flatbuffers" ]; then
    echo "-- flatbuffers: fetching headers (${FLATBUFFERS_REF})"
    mkdir -p "$(dirname "$FLATBUFFERS_SRC")"
    git clone --depth=1 --branch "$FLATBUFFERS_REF" https://github.com/google/flatbuffers.git "$FLATBUFFERS_SRC"
  fi

  # ld.gold (pinned by the upstream Makefile) cannot handle Debian's
  # thin-archive abseil libraries and fails with the misleading
  # "cannot find -labsl_flags". The default bfd linker handles thin archives,
  # so drop the -fuse-ld=gold pin (small, idempotent sed patch).
  sed -i 's/-fuse-ld=gold //' "$EDGETPU_SRC/makefile_build/Makefile"

  # bookworm's abseil (20220623) no longer ships libabsl_flags - it was split
  # into libabsl_flags_parse/config/commandlineflag/... (all present, .a and .so).
  # Map the old -labsl_flags link flag to the new set. The trailing space in the
  # pattern ensures -labsl_flags_internal etc. are not touched.
  sed -i 's/-labsl_flags /-labsl_flags_parse -labsl_flags_config -labsl_flags_commandlineflag -labsl_flags_commandlineflag_internal -labsl_flags_private_handle_accessor -labsl_flags_program_name -labsl_flags_usage -labsl_flags_usage_internal /' "$EDGETPU_SRC/makefile_build/Makefile"

  echo "-- building natively via makefile_build (no Bazel, no docker)"
  # GCC 12 (bookworm) no longer provides transitive standard-library includes the
  # 2021-era libedgetpu sources relied on (size_t from <cstddef>, uint32_t from
  # <cstdint>). Force-include them globally via the overridable CC/CXX variables
  # instead of patching the upstream sources.
  BUILD_CXX="g++ -I$FLATBUFFERS_SRC/include -include cstddef -include cstdint"
  BUILD_CC="gcc -include stddef.h -include stdint.h"
  (
    cd "$EDGETPU_SRC/makefile_build"
    TFROOT="$TF_SRC" make -j"$(nproc)" libedgetpu-throttled \
      CXX="$BUILD_CXX" CC="$BUILD_CC"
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

# Edge TPU python stack is NOT on PyPI/piwheels - Google serves it from its own
# index. Best effort: the OCR service runs in Tesseract-fallback mode without it.
GOOGLE_CORAL_INDEX="https://google-coral.github.io/py-repo/"
if ! sudo "$INSTALL_DIR/.venv/bin/pip" install --extra-index-url "$GOOGLE_CORAL_INDEX" tflite_runtime; then
  echo "WARN: tflite_runtime could not be installed - TPU detection unavailable (fallback OCR)." >&2
fi

# we only want to start up the service manually
# 5. systemd service (unit already points LD_LIBRARY_PATH to $EDGETPU_HOME/lib)
#sudo cp "$INSTALL_DIR/scripts/ocrraspi.service" /etc/systemd/system/ocrraspi.service
#sudo systemctl daemon-reload
#sudo systemctl enable ocrraspi.service
#sudo systemctl restart ocrraspi.service

#echo "== done. Health check: =="
#sleep 2
#curl -s http://localhost:8000/health || echo "(service still starting, check: journalctl -u ocrraspi -f)"
