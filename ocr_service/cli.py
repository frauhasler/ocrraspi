"""Console entry point: `ocrraspi` runs the service (issue #24).

Replaces the uvicorn invocation logic that previously lived in
scripts/startup.sh: config from --config/config.yaml/env, CLI overrides for
host, port and log level, then uvicorn.serve on the fully configured app.
"""
import argparse
import logging
import sys
from typing import List, Optional

from ocr_service.config import Config, load_config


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


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_runtime_config(args)

    import uvicorn
    from ocr_service.api import create_app

    app = create_app(cfg)
    logging.getLogger("ocrraspi").info(
        "starting ocrraspi on %s:%s (config: %s)", cfg.host, cfg.port,
        args.config)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
