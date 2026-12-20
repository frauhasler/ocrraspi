# ocrraspi

A Python-based OCR background service with hardware-accelerated text detection -
USB Google Coral TPU on Raspberry Pi 4/5 or AMD64, with AMD XDNA2 NPU and Vulkan
GPU backends on the roadmap (issues #27, #28).

Uploaded documents (JPG, PNG, TIFF, BMP, PDF) are processed through a two-stage pipeline:

1. **Text detection** on the Coral TPU (DBNet-style model, Edge TPU compiled) finds text regions fast.
2. **Text recognition** with Tesseract (German + English) on the CPU, per region.

If no TPU or model is available, the service automatically falls back to classic full-page Tesseract OCR.

## Architecture

```
            +-----------+   +----------------+
 upload --> | FastAPI    |   | /jobs/{id}     |  (async mode: 202 + polling)
            | /ocr       |   +----------------+
            | /jobs      |
            | /metrics   |        OCR never blocks the event loop:
            | /health    |        worker threads, bounded by max_workers
            +-----------+
                  |
                  v
            +----------------+     +-------------------------------+
            | PDF -> images  |     | detector backend registry      |
            | (pypdfium2)    |     | (runtime hardware discovery)   |
            +----------------+     +-------------------------------+
                   |                 |  auto-priority:               |
                   v                 v  edgetpu -> xdna2 -> vulkan -> cpu
            +----------------------------+
            | detection backend          |  per-backend model, normalized
            | (prob map -> regions)      |  prob-map contract, shared
            +----------------------------+  postprocess, per-request fallback
                   |
                   v
            +---------------+
            | Tesseract OCR |  (deu+eng, per region)
            +---------------+
                   |
                   v
            text / JSON (+ optional save), request id on every response
```

## Requirements

- Raspberry Pi 4/5 (aarch64) **or** an AMD64 machine (both fully supported)
- optional: USB Google Coral (works on both architectures via USB)
- Tesseract incl. German: `tesseract-ocr tesseract-ocr-deu`
- Python 3.9+

## Edge TPU runtime (libedgetpu) from source

The Debian package `libedgetpu1-std` is **no longer available** in the Coral apt
repository. `scripts/install.sh` therefore builds `libedgetpu` from the upstream
GitHub repository (`https://github.com/google-coral/libedgetpu`).

**Build path (issues #9-#14, #30):** the installer picks the build path by
architecture (`uname -m`, issue #26):

| architecture | libedgetpu build |
| --- | --- |
| aarch64 (Pi 4/5) | native via upstream `makefile_build` - no Bazel, no docker |
| x86_64 (AMD64) | official docker build (`make`, CPU=k8) - requires docker |
| other | skipped, service runs in CPU fallback mode |

aarch64 specifics: the official Bazel build fails on the Pi (Bazel 9 removed
legacy rules; Bazel 6.5 fails on undeclared system headers), so the installer
uses the upstream **`makefile_build`** with Debian packages (`libabsl-dev`,
`libflatbuffers-dev`, `flatbuffers-compiler`, `libusb-1.0-0-dev`, `xxd`),
pinned TF 2.5 sources and a regenerated TF schema (single flatbuffers version).

- Clones the pinned libedgetpu release (`release-grouper`) into `~/src/libedgetpu`.
- aarch64 only: fetches the pinned TensorFlow sources (TF 2.5.x,
  `a4dfb8d...`) into `~/src/tensorflow` (shallow, commit only) and regenerates
  the TF schema with the system flatc (issue #30).
- Builds the **throttled** ("standard") runtime natively:
  `TFROOT=~/src/tensorflow make libedgetpu-throttled`
- Installs the library into the **user home directory** (`~/.local/lib`) with
  version symlinks (`libedgetpu.so.1.0` -> `.so.1` -> `.so`) and the public
  headers into `~/.local/include`.
- Verifies the produced library matches the host architecture (`file` check) and aborts otherwise.
- Copies the USB Coral **udev rule** so the service user can access the accelerator.
- `scripts/startup.sh` exports `LD_LIBRARY_PATH=$HOME/.local/lib` and starts the
  service manually (systemd unit available but disabled by default).

Re-run safe: re-running the installer skips clone/build unless `FORCE=1` is set.

Verify the runtime manually:

```bash
export LD_LIBRARY_PATH=$HOME/.local/lib
file ~/.local/lib/libedgetpu.so.1.0   # must say: ELF 64-bit ... ARM aarch64
python3 -c "from pycoral.adapters import common; print('edge tpu runtime ok')"
```

## Quick start (on the Pi)

**Tip:** the first install (source builds + large pip downloads) can take a long
time. Run it inside `tmux` or `screen` so an SSH disconnect cannot abort it:

```bash
sudo apt install -y tmux
tmux                        # survives SSH drops; detach with Ctrl-b d
git clone https://github.com/frauhasler/ocrraspi.git
cd ocrraspi
chmod +x scripts/install.sh
./scripts/install.sh        # re-run safe; FORCE=1 rebuilds from scratch
```

The installer sets up system packages, builds libedgetpu from source into your
home directory, creates a virtualenv, and prints a hint on how to start the
service manually:

```bash
bash scripts/startup.sh    # foreground, logs to terminal + ~/ocrraspi_console.log
```

## Usage

```bash
# plain text result
curl -F "file=@scan.png" http://<pi>:8000/ocr

# structured JSON (regions with boxes + confidence), also save to output dir
curl -F "file=@scan.png" "http://<pi>:8000/ocr?output_mode=json&save=true"

# health / hardware status
curl http://<pi>:8000/health

# async mode (issue #20): returns 202 immediately with a job id; the OCR runs
# in a worker thread, so /health stays responsive even for large PDFs
curl -F "file=@scan.pdf" "http://<pi>:8000/ocr?async=true"
curl http://<pi>:8000/jobs/<job_id>    # status: queued|running|done|error + result

# Prometheus metrics (request counters, latency histogram, OCR jobs, backend)
curl http://<pi>:8000/metrics

# every response carries an X-Request-ID header (echoed if you send your own);
# all errors use one JSON shape: {"error": {"code", "message"}, "request_id"}
```

## Configuration

`config.yaml` (every value can be overridden with env var `OCRRASPI_<KEY>`; values are validated by pydantic - invalid config fails fast at startup):

| key | default | description |
| --- | --- | --- |
| host / port | 0.0.0.0 / 8000 | HTTP bind address |
| languages | deu+eng | Tesseract language packs |
| output_mode | text | default response format (text / json) |
| output_dir | ./output | where saved results go |
| max_upload_mb | 25 | upload size limit |
| pdf_scale | 2.5 | PDF render scale (~300 DPI) |
| accelerator | auto | auto \| edgetpu \| xdna2 \| vulkan \| cpu (issue #25) |
| models | {edgetpu: ...} | per-backend model paths |
| detector_input_size | 736 | fallback input size; real shape is read from the model |
| max_workers | 2 | concurrent OCR worker threads (issue #20) |
| rate_limit_enabled | false | enable per-client-IP limits on `POST /ocr` (issue #44) |
| rate_limit_ocr_per_minute | 10 | token-bucket capacity and refill rate per minute |
| rate_limit_ocr_per_hour | 100 | token-bucket capacity and refill rate per hour |
| preprocess | false | auto-rotate (tesseract OSD) + deskew before OCR (issue #21) |
| preprocess_denoise | false | additionally denoise + CLAHE contrast (slow, for photos) |
| tls_enabled | false | serve HTTPS on tls_port from the PKCS#12 keystore (issue #41) |
| tls_port | 8443 | HTTPS listener port (issue #41) |
| tls_keystore | certs/ocrraspi.p12 | local PKCS#12 keystore with key + certificate |
| tls_keystore_password | (empty) | keystore password; env override OCRRASPI_TLS_KEYSTORE_PASSWORD, never logged |
| tls_min_version | TLSv1.2 | TLSv1.2 \| TLSv1.3 (issue #41) |
| tls_only | false | true: disable the plain HTTP listener (needs tls_enabled) |

**Rate limiting (issue #44):** with `rate_limit_enabled: true`, synchronous and
asynchronous `POST /ocr` requests are limited per direct client IP using
in-memory token buckets. Exceeding either limit returns 429 with a JSON error
and a `Retry-After` header; `/health` and the other endpoints are not limited.
Rejected requests are counted in `ocr_rate_limited_total{client_ip="..."}`.
State is local to one process and is not shared between replicas. Forwarding
headers are not trusted; behind a reverse proxy, the proxy's IP is the limited
client.

**Preprocessing (issue #21):** with `preprocess: true` each page is auto-rotated
(Tesseract OSD, only when orientation confidence is high) and deskewed
(OpenCV text-mask angle, capped at +/-15 deg). Typical added latency on a
Pi 5: OSD ~0.2-0.5 s per page, deskew ~50-150 ms. `preprocess_denoise`
adds denoising + CLAHE contrast (roughly 0.5-1 s per page) and is only worth
it for photos, not clean scans.

**HTTPS / TLS (issue #41):** with `tls_enabled: true` the service serves HTTPS
on `tls_port` from a local PKCS#12 keystore (`tls_keystore`); the plain HTTP
listener stays on `port` unless `tls_only: true`. Create the keystore with:

```bash
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
    -keyout key.pem -out cert.pem -subj "/CN=ocrraspi"
openssl pkcs12 -export -inkey key.pem -in cert.pem \
    -out certs/ocrraspi.p12 -passout pass:<keystore-password>
rm key.pem
```

Set the password in production via the environment
(`OCRRASPI_TLS_KEYSTORE_PASSWORD`), not in config.yaml. A missing keystore or
wrong password fails fast at startup - never a silent plain-HTTP fallback.

**Model file:** place an Edge TPU-compiled text-detection model (e.g. DBNet
int8, fully quantized, compiled with `edgetpu_compiler`) at
`models/dbnet_int8_edgetpu.tflite`. Without it the service runs in fallback
mode (full-page Tesseract), which works but is slower.

**Model configuration migration (v0.5.0):** the legacy top-level `model_path`
key and `OCRRASPI_MODEL_PATH` environment variable are removed and rejected at
startup. Move the value to the appropriate backend entry instead:

```yaml
models:
  edgetpu: "models/dbnet_int8_edgetpu.tflite"
  # xdna2: "models/dbnet_xdna2.onnx"
  # vulkan: "models/dbnet_ncnn.param"
```

## Running locally / Development

The service is an installable package (issue #24):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"      # package + test deps
ocrraspi                      # run the service (config.yaml + env overrides)
ocrraspi --host 127.0.0.1 --port 8000 --log-level DEBUG
python -m ocr_service         # alias
uvicorn ocr_service.api:app --reload   # dev mode with auto-reload
pytest -v                     # unit tests
pytest -v -m integration      # integration tests (needs tesseract, sockets)
```

Unit tests run anywhere (mocked); integration tests need tesseract installed.
CI requires at least 80% total coverage. Run the same check locally with:

```bash
pytest -v --cov=ocr_service --cov-report=term-missing --cov-report=xml --cov-fail-under=80
```

Dependency metadata lives in `pyproject.toml`; `requirements.txt` mirrors it
for the on-device installer - keep both in sync when adding dependencies.

## License

Apache License 2.0
