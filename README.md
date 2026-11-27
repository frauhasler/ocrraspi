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
- USB Google Coral (Edge TPU runtime: `libedgetpu1-std`)
- Tesseract incl. German: `tesseract-ocr tesseract-ocr-deu`
- Python 3.9+

## Quick start (on the Pi)

```bash
git clone https://github.com/frauhasler/ocrraspi.git
cd ocrraspi
chmod +x scripts/install.sh
./scripts/install.sh
```

The installer sets up system packages, a virtualenv, and a systemd service
(`ocrraspi.service`, auto-start on boot, restart on failure).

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
