"""Small JSON files that several processes read and write at the same time: what was asked, what was found, what became of it."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

_HAS_TO_BE_THERE: Any = object()


def write(file: Path, value: Any) -> None:
    """Whole or not at all, also when two write at once. A folder that is gone stays gone."""
    part = file.with_name(f".{uuid.uuid4().hex}.part")
    part.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(part, file)


def read(file: Path, missing: Any = _HAS_TO_BE_THERE) -> Any:
    """`missing`: what it is when there is no such file. A number that is none is None: the page's JSON knows no NaN."""
    try:
        return json.loads(file.read_text(), parse_constant=lambda _: None)
    except FileNotFoundError:
        if missing is _HAS_TO_BE_THERE:
            raise
        return missing


def found(file: Path) -> Any | None:
    """What somebody else wrote, such as a run; None: it is not there, or nobody can read it."""
    try:
        return read(file)
    except (OSError, ValueError):
        return None
