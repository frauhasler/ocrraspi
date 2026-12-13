"""Console entry point: `ocrraspi` runs the service (issue #24).

Replaces the uvicorn invocation logic that previously lived in
scripts/startup.sh: config from --config/config.yaml/env, CLI overrides for
host, port and log level, then uvicorn.serve on the fully configured app.
HTTPS (issue #41): with tls_enabled the service additionally (tls_only:
exclusively) serves on tls_port with an SSLContext derived from the local
PKCS#12 keystore; a broken TLS config fails fast instead of degrading to
plain HTTP.
"""
import argparse
import logging
import sys
import threading
from typing import List, Optional

from ocr_service.config import Config, load_config
from ocr_service.tls import TlsError, build_ssl_context


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ocrraspi",
        description="OCR service with hardware-accelerated text detection")
    p.add_argument("--config", default="config.yaml",
                   help="path to the YAML config file (default: config.yaml)")
    p.add_argument("--host", default=None,
                   help="override the bind host (default from config)")
    p.add_argument("--port", type=int, default=None,
                   help="override the bind port (default from config)")
    p.add_argument("--log-level", default=None, dest="log_level",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                   help="override the log level (default from config)")
    return p


def load_runtime_config(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config)
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.log_level:
        cfg.log_level = args.log_level
    return cfg


def serve(cfg: Config, app) -> int:
    """Run uvicorn on the configured listeners (plain and/or TLS, issue #41)."""
    import uvicorn

    log = logging.getLogger("ocrraspi")
    ssl_ctx = build_ssl_context(cfg) if cfg.tls_enabled else None
    if ssl_ctx is None:
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
        return 0
    if not cfg.tls_only:  # keep the plain HTTP listener alongside HTTPS
        plain = uvicorn.Server(uvicorn.Config(
            app, host=cfg.host, port=cfg.port, log_level="info"))
        threading.Thread(target=plain.run, name="http-listener",
                         daemon=True).start()
        log.info("plain HTTP listener on %s:%s", cfg.host, cfg.port)
    log.info("HTTPS listener on %s:%s (TLS >= %s, keystore %s)",
             cfg.host, cfg.tls_port, cfg.tls_min_version, cfg.tls_keystore)
    uvicorn.run(app, host=cfg.host, port=cfg.tls_port, ssl=ssl_ctx,
                log_level="info")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_runtime_config(args)

    from ocr_service.api import create_app

    app = create_app(cfg)
    logging.getLogger("ocrraspi").info(
        "starting ocrraspi on %s:%s (config: %s)", cfg.host, cfg.port,
        args.config)
    try:
        return serve(cfg, app)
    except TlsError as exc:  # fail fast, never a silent HTTP fallback
        logging.getLogger("ocrraspi").error("TLS configuration error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
