"""What others wrote for the page: fetched once, checked by its sha256, then served from the cache without a network."""

from __future__ import annotations

import functools
import hashlib
import os
import tomllib
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import kept

TABLE = Path(__file__).with_name("libraries.toml")
PATIENCE_S = 30


@dataclass(frozen=True)
class File:
    place: str  # <library>-<version>/<name>: below /lib/ on the server and in the cache
    address: str
    sha256: str
    imported_as: str | None


@functools.cache
def _table() -> dict[str, dict[str, Any]]:
    return tomllib.loads(TABLE.read_text())


def listed() -> list[dict[str, str]]:
    """Whose work it is and under which licence, with the address of its text."""
    return [
        {
            "name": name,
            "version": its["version"],
            "licence": its["licence"],
            "text": f"/lib/{name}-{its['version']}/LICENSE",
        }
        for name, its in _table().items()
    ]


@functools.cache
def files() -> tuple[File, ...]:
    return tuple(
        File(
            f"{name}-{its['version']}/{file['name']}",
            file.get("from", its["from"] + file["name"]),
            file["sha256"],
            file.get("as"),
        )
        for name, its in _table().items()
        for file in its["files"]
    )


def folder() -> Path:
    return kept("lib")


def missing() -> list[File]:
    return [file for file in files() if not (folder() / file.place).exists()]


def fetch() -> None:
    """Bring what is missing. A file that is there was checked before it got its name. Raises OSError when a file cannot be reached
    and ValueError when it is not the one that the table names."""
    for file in missing():
        with urllib.request.urlopen(file.address, timeout=PATIENCE_S) as answer:
            body = answer.read()
        if (found := hashlib.sha256(body).hexdigest()) != file.sha256:
            raise ValueError(f"{file.address} has the sha256 {found}, not {file.sha256}")
        target = folder() / file.place
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f".{uuid.uuid4().hex}.part")
        part.write_bytes(body)
        os.replace(part, target)


def imports() -> dict[str, str]:
    """The import map of the page: the name under which a module is imported -> its address on the server."""
    return {file.imported_as: f"/lib/{file.place}" for file in files() if file.imported_as}
