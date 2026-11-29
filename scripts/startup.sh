#!/usr/bin/env bash
# Start ocrraspi manually in a terminal session (alternative to the systemd unit).
# Output goes to the terminal AND to a log file.
set -euo pipefail

# libedgetpu lives in the *current user's* home (install.sh uses $HOME/.local)
export LD_LIBRARY_PATH="$HOME/.local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

APPHOME="/opt/ocrraspi"
APPHOST="0.0.0.0"
APPPORT=8000

# uvicorn must run from the app dir: ocr_service package, config.yaml, models/
if [ ! -x "$APPHOME/.venv/bin/uvicorn" ]; then
  echo "ERROR: $APPHOME/.venv/bin/uvicorn not found - run scripts/install.sh first." >&2
  exit 1
fi
cd "$APPHOME"

# Log file: prefer /opt/ocrraspi/log, fall back to $HOME (the install dir is
# root-owned, so writing there may not be permitted).
LOGFILE="$APPHOME/log/console.log"
if ! mkdir -p "$APPHOME/log" 2>/dev/null || ! touch "$LOGFILE" 2>/dev/null; then
  LOGFILE="$HOME/ocrraspi_console.log"
  echo "INFO: cannot write $APPHOME/log, using $LOGFILE"
fi

echo "== starting ocrraspi on $APPHOST:$APPPORT (log: $LOGFILE) =="
"$APPHOME/.venv/bin/uvicorn" ocr_service.api:app \
  --host "$APPHOST" --port "$APPPORT" 2>&1 | tee -a "$LOGFILE"
