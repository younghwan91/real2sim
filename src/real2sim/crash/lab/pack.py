"""Arrays for a page: the length of the head, the head as JSON, then the arrays, all little-endian and packed with gzip. `web/pack.js` reads it."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

ALIGNED = 8  # bytes


def write(target: Path, head: dict[str, Any], **arrays: np.ndarray) -> int:
    """The size of the file. The head says under `arrays` for every one its `type`, its `shape` and where it begins, counted from the end of the head."""
    table, bodies, at = {}, [], 0
    for name, array in arrays.items():
        body = np.ascontiguousarray(array, array.dtype.newbyteorder("<")).tobytes()
        table[name] = {"type": array.dtype.name, "shape": list(array.shape), "at": at}
        bodies.append(body + bytes(-len(body) % ALIGNED))
        at += len(bodies[-1])
    text = json.dumps(head | {"arrays": table}, separators=(",", ":")).encode()
    text += b" " * (-(4 + len(text)) % ALIGNED)
    packed = gzip.compress(b"".join([np.array(len(text), "<u4").tobytes(), text, *bodies]), 9, mtime=0)
    target.write_bytes(packed)
    return len(packed)


def steps(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """The first value and then the differences from one to the next, which pack better."""
    return np.diff(values, axis=axis, prepend=np.zeros_like(np.take(values, [0], axis)))
