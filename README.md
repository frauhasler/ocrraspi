# ocrraspi

A Python-based OCR background service for Raspberry Pi 4/5 using a USB Google Coral TPU.

Uploaded documents (JPG, PNG, TIFF, BMP, PDF) are processed through a two-stage pipeline:

1. **Text detection** on the Coral TPU (DBNet-style model, Edge TPU compiled) finds text regions fast.
2. **Text recognition** with Tesseract (German + English) on the CPU, per region.

If no TPU or model is available, the service automatically falls back to classic full-page Tesseract OCR.

## Architecture

```
            +-----------+     +----------------+     +---------------+
 upload --> | FastAPI    | --> | PDF -> images  | --> | TPU detector  |
            | /ocr,      |     | (pypdfium2)    |     | (Edge TPU)    |
            | /health   |     +----------------+     +-------+-------+
            +-----------+                                   | regions
                  ^                                          v
                  |                                 +---------------+
                  +--------- text / JSON --------- | Tesseract OCR |
                     (response + optional save)   | (deu+eng)     |
                                                  +---------------+
```

## Requirements

- Raspberry Pi 4 or 5, Raspberry Pi OS (64-bit recommended)
- USB Google Coral
- Tesseract incl. German: `tesseract-ocr tesseract-ocr-deu`
- Python 3.9+

## Edge TPU runtime (libedgetpu) from source

The Debian package `libedgetpu1-std` is **no longer available** in the Coral apt
repository. `scripts/install.sh` therefore builds `libedgetpu` from the upstream
GitHub repository (`https://github.com/google-coral/libedgetpu`).

Two upstream pitfalls are handled automatically (see issues #9-#13):

1. **Bazel version:** libedgetpu is an unmaintained, WORKSPACE-based project and
   does **not** build with current Bazel (legacy rules removed, bzlmod default).
   The installer pins `USE_BAZEL_VERSION=6.5.0`, fetched via **bazelisk**
   (installed to `~/.local/bin/bazel`).
2. **CPU target:** the upstream Makefile defaults to `--cpu=k8` (**x86-64**!). The
   installer therefore builds natively with `make CPU=aarch64 libedgetpu-direct
   libedgetpu-throttled` so the library matches the Pi. The docker build path is
   opt-in only (`USE_DOCKER=1`), as it targets other architectures by default.

The build:

- Clones the latest source into `~/src/libedgetpu`.
- Builds the **throttled** ("standard") runtime by default and installs it into
  the **user home directory** (`~/.local/lib`) - no system-wide install. Version
  symlinks (`libedgetpu.so.1.0` -> `.so.1` -> `.so`) are created automatically.
- Verifies the produced library is really aarch64 (`file` check) and aborts otherwise.
- Copies the USB Coral **udev rule** so the service user can access the accelerator.
- `scripts/ocrraspi.service` sets `Environment=LD_LIBRARY_PATH=/home/pi/.local/lib`
  so the service always finds the library.

Re-run safe: re-running the installer skips clone/build unless `FORCE=1` is set.
`FORCE=1` also re-downloads bazelisk and rebuilds with the pinned Bazel version.

Verify the runtime manually:

```bash
export LD_LIBRARY_PATH=$HOME/.local/lib
file ~/.local/lib/libedgetpu.so.1.0   # must say: ELF 64-bit ... ARM aarch64
python3 -c "from pycoral.adapters import common; print('edge tpu runtime ok')"
```

## Quick start (on the Pi)

```bash
git clone https://github.com/frauhasler/ocrraspi.git
cd ocrraspi
chmod +x scripts/install.sh
./scripts/install.sh
```

The installer sets up system packages, installs bazelisk, pins Bazel 6.5.0,
builds libedgetpu from source into your home directory, creates a virtualenv,
and installs a systemd service (`ocrraspi.service`, auto-start on boot).

## Usage

```bash
# plain text result
curl -F "file=@scan.png" http://<pi>:8000/ocr

# structured JSON (regions with boxes + confidence), also save to output dir
curl -F "file=@scan.png" "http://<pi>:8000/ocr?output_mode=json&save=true"

# health / hardware status
curl http://<pi>:8000/health
```

## Configuration

`config.yaml` (every value can be overridden with env var `OCRRASPI_<KEY>`):

| key | default | description |
| --- | --- | --- |
| host / port | 0.0.0.0 / 8000 | HTTP bind address |
| languages | deu+eng | Tesseract language packs |
| output_mode | text | default response format (text / json) |
| output_dir | ./output | where saved results go |
| max_upload_mb | 25 | upload size limit |
| pdf_scale | 2.5 | PDF render scale (~300 DPI) |
| model_path | models/dbnet_int8_edgetpu.tflite | Edge TPU detection model |
| detector_input_size | 736 | model input resolution |

**Model file:** place an Edge TPU-compiled text-detection model (e.g. DBNet
int8, fully quantized, compiled with `edgetpu_compiler`) at
`models/dbnet_int8_edgetpu.tflite`. Without it the service runs in fallback
mode (full-page Tesseract), which works but is slower.

## Development

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -v
uvicorn ocr_service.api:app --reload
```

Unit tests run anywhere (mocked); integration tests need tesseract installed.

## License

Apache License 2.0
