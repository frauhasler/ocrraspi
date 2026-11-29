#! /usr/bin/bash

#set the current environment
#since we have some local files within the users home:
export LD_LIBRARY_PATH=/home/pi/.local/lib
APPHOST="0.0.0.0"
APPPORT=8000
APPHOME="/opt/ocrraspi/.venv"

APPLOGHOME="$APPHOME/log"
APPLOGFILE="$APPLOGHOME/console.log"

if [ ! -d $APPHOME ]; then
  exit 1
fi
$APPHOME/bin/uvicorn ocr_service.api:app --host $APPHOST --port $APPPORT 2>&1>$APPLOGFILE


