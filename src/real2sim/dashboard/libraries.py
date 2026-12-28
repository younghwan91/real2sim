"""What others wrote for the page: fetched once, checked by its sha256, then served from the cache without a network."""

from __future__ import annotations

import functools
import hashlib
import os
import socket
import time
import tomllib
import urllib.request
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import kept

TABLE = Path(__file__).with_name("libraries.toml")
PATIENCE_S = 30
PAUSES_S = 1, 2, 4  # before all hosts are asked again
# After which a host is not asked again: what it answers for good, no network at all, and a silence that was waited for long enough
GONE, SILENT = {400, 404, 410}, (socket.gaierror, TimeoutError)


@dataclass(frozen=True)
class File:
    place: str  # <library>-<version>/<name>: below /lib/ on the server and in the cache
    addresses: tuple[str, ...]  # of the very same file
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
            "text": f"lib/{name}-{its['version']}/LICENSE",
        }
        for name, its in _table().items()
    ]


@functools.cache
def files() -> tuple[File, ...]:
    return tuple(
        File(
            f"{name}-{its['version']}/{file['name']}",
            tuple(file.get("from") or (host + file["name"] for host in its["from"])),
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


class Unreachable(OSError):
    """None of the hosts gave what the page needs."""

    def __init__(self, file: File, why: Sequence[Exception]) -> None:
        self.hosts = ", ".join(str(urlsplit(address).hostname) for address in file.addresses)
        tried = "; ".join(f"{address}: {error}" for address, error in zip(file.addresses, why, strict=True))
        super().__init__(
            f"{file.place} cannot be fetched ({tried}). The page needs it once, for its first start. Is this computer connected to the "
            "internet? If it is, these hosts are busy, and a later try will do."
        )


def fetch() -> None:
    """Bring what is missing. A file that is there was checked before it got its name. Raises Unreachable when no host gives a file and
    ValueError when all give another one than the table names."""
    for file in missing():
        body = _brought(file)
        target = folder() / file.place
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f".{uuid.uuid4().hex}.part")
        part.write_bytes(body)
        os.replace(part, target)


def _brought(file: File) -> bytes:
    """From the first host that has it. When none gives it, all are asked again after a pause: one may be busy, or a line has broken."""
    for pause in (*PAUSES_S, None):
        why: list[Exception] = []
        for address in file.addresses:
            try:
                return _checked(address, file.sha256)
            except (OSError, HTTPException, ValueError) as error:
                why.append(error)
        if all(isinstance(error, ValueError) for error in why):
            raise why[0]
        if pause is None or all(map(_is_for_good, why)):
            break
        time.sleep(pause)
    raise Unreachable(file, why)


def _checked(address: str, sha256: str) -> bytes:
    with urllib.request.urlopen(address, timeout=PATIENCE_S) as answer:
        body = answer.read()
    if (found := hashlib.sha256(body).hexdigest()) != sha256:
        raise ValueError(f"{address} has the sha256 {found}, not {sha256}")
    return body


def _is_for_good(error: Exception) -> bool:
    known = getattr(error, "code", None) in GONE or isinstance(getattr(error, "reason", error), SILENT)
    return known or isinstance(error, ValueError)


def imports() -> dict[str, str]:
    """The import map of the page: the name under which a module is imported -> its address below that of the page."""
    return {file.imported_as: f"./lib/{file.place}" for file in files() if file.imported_as}
