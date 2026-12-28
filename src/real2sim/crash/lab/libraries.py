"""What others wrote for the page: brought once, checked by its sha256, kept in the cache, and laid into the folder of every page."""

from __future__ import annotations

import hashlib
import shutil
import tomllib
import urllib.request
from pathlib import Path

from ...contract import media

TABLE = Path(__file__).with_name("libraries.toml")
PATIENCE_S = 30


def into(folder: Path) -> dict[str, str]:
    """The import map of the page: the name under which a module is imported -> its place in the folder."""
    names = {}
    for library, its in tomllib.loads(TABLE.read_text()).items():
        for file in its["files"]:
            place = f"lib/{library}-{its['version']}/{file['name']}"
            (folder / place).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_kept(its["from"] + file["name"], file["sha256"]), folder / place)
            if "as" in file:
                names[file["as"]] = f"./{place}"
    return names


def _kept(address: str, sha256: str) -> Path:
    kept = media.cache_dir() / "crash-lab" / sha256
    if not kept.exists():
        with urllib.request.urlopen(address, timeout=PATIENCE_S) as answer:
            body = answer.read()
        if (found := hashlib.sha256(body).hexdigest()) != sha256:
            raise ValueError(f"{address} has the sha256 {found}, not {sha256}")
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(".part")
        part.write_bytes(body)
        part.replace(kept)
    return kept
