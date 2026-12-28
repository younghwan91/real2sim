"""The files of the clips. Git keeps none of them, only `data/clips/<clip>/source.json` with the address, size and sha256
of each: `r2s run` fetches what its recipe names, `r2s fetch CLIP` a whole clip.

Take 2 of a clip is held out for scoring, and so is a file that its source.json calls `sealed`: they stay where they are unless a recipe
says `holdout = true` or somebody asks for them. Nobody has opened a sealed file, so its sha256 may be missing, and its size is what is
checked. A file that is here with the right hash is left alone, one with another hash is named and not replaced.
Nothing that is fetched is executed.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import PROJECT
from .store import digest

CLIPS = PROJECT / "data" / "clips"


@dataclass(frozen=True)
class File:
    folder: Path  # of the clip
    name: str  # its path in there
    url: str
    size: int  # bytes
    sha256: str  # "": nobody has opened it
    seen: str  # the day on which the address served this content
    sealed: bool = False

    @property
    def path(self) -> Path:
        return self.folder / self.name

    @property
    def held_out(self) -> bool:
        return self.sealed or re.search(r"take-0*2(?!\d)", self.name) is not None

    def is_at(self, place: Path) -> bool:
        """Whether that is this file."""
        return digest(place) == self.sha256 if self.sha256 else place.stat().st_size == self.size


def about(clip: str) -> dict[str, Any]:
    """What the source.json of a clip says."""
    try:
        return json.loads((CLIPS / clip / "source.json").read_text())
    except FileNotFoundError:
        raise LookupError(f"there is no clip {clip}; there are {', '.join(known())}") from None


def known() -> list[str]:
    return sorted(file.parent.name for file in CLIPS.glob("*/source.json"))


def files(clip: str) -> list[File]:
    return [_file(CLIPS / clip, entry) for entry in about(clip)["files"]]


def _file(folder: Path, entry: dict[str, Any]) -> File:
    seen = entry.get("fetched_utc") or entry["seen_utc"]  # of a sealed one: when the server said how large it is
    name, url, size, sealed = entry["path"], entry["url"], int(entry["size"]), entry.get("sealed", False)
    return File(folder, name, url, size, entry["sha256"] or "", seen[:10], sealed)


def listed(place: Path) -> list[File]:
    """The files of a clip that belong at this path or below it, whether they are here or not."""
    if CLIPS not in place.parents or (clip := place.relative_to(CLIPS).parts[0]) not in known():
        return []
    return [file for file in files(clip) if place in (file.path, *file.path.parents)]


def away(places: Iterable[Path]) -> list[File]:
    """Those of them that are not here."""
    return [file for place in places for file in listed(place) if not file.path.exists()]


def fetch(wanted: Iterable[File]) -> list[str]:
    """Bring these files here. Returns what did not work."""
    with ThreadPoolExecutor(8) as pool:
        return [problem for problem in pool.map(_fetch, wanted) if problem]


def _fetch(file: File) -> str:
    """Why this file did not come, or an empty text when it is here with the right hash."""
    target = file.path.resolve()
    if not target.is_relative_to(file.folder.resolve()):
        return f"{file.name}: outside the clip's folder"
    if target.is_file():
        return "" if file.is_at(target) else f"{file.name}: another file is there; move it away first"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.{os.getpid()}.part")  # two runs may want it at the same time
    try:
        request = urllib.request.Request(file.url, headers={"User-Agent": "research-client/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        if not file.is_at(part):
            return f"{file.name}: the source now serves other content than on {file.seen}"
        os.replace(part, target)
    except OSError as error:
        return f"{file.name}: {error}"
    finally:
        part.unlink(missing_ok=True)
    return ""
