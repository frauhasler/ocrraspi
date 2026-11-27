"""Result formatting and persistence."""
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")

def format_text(pages: List[Dict]) -> str:
    """Concatenate page texts, pages separated by a blank line."""
    return "\f".join(
        "\n".join(p.get("lines") or [p.get("text", "")]).strip()
        for p in pages
    )

def format_json(pages: List[Dict], meta: Dict) -> Dict:
    return {
        "pages": [
            {
                "page": p.get("page", 1),
                "text": p.get("text", ""),
                "regions": p.get("regions", []),
            }
            for p in pages
        ],
        "meta": meta,
    }

def save_result(content: str, output_dir: str, source_name: str,
                fmt: str) -> Path:
    """Write .txt or .json file; returns the written path."""
    ext = "json" if fmt == "json" else "txt"
    stem = _SAFE.sub("_", Path(source_name).stem) or "result"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}_{int(time.time())}.{ext}"
    path.write_text(content, encoding="utf-8")
    logger.info("Result saved to %s", path)
    return path

def result_to_string(result, fmt: str) -> str:
    if fmt == "json":
        return json.dumps(result, ensure_ascii=False, indent=2)
    return result if isinstance(result, str) else result.get("text", "")
