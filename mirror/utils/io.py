"""I/O helpers for JSON and file utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import orjson


def read_json(path: Path) -> Any:
    """Read JSON using orjson first and fallback to stdlib json when needed."""
    data = path.read_bytes()
    try:
        return orjson.loads(data)
    except orjson.JSONDecodeError:
        return json.loads(data.decode("utf-8"))


def write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Write JSON with UTF-8 and stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=True)
    path.write_text(content + "\n", encoding="utf-8")


def slugify(name: str) -> str:
    """Slugify a scenario name for collection IDs and filesystem use."""
    import re

    base = name.strip().lower()
    base = re.sub(r"[^\w\s-]", "", base, flags=re.UNICODE)
    base = re.sub(r"[-\s]+", "_", base)
    return base.strip("_") or "scenario"
