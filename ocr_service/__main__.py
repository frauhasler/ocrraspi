"""Support `python -m ocr_service` as an alias for the ocrraspi CLI."""
import sys

from ocr_service.cli import main

if __name__ == "__main__":
    sys.exit(main())
