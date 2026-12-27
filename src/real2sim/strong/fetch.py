"""Brings the weights of a gated model to the volume `r2s-cache`, once. The containers that use them never see the token.

    uv run python -m real2sim.strong.fetch sam3d sam31

A container without a GPU and with nothing but Python's own library reads the files at the pinned revision from their maker's
page, checks each against the hash of the public listing and only then gives it its name. A file that is there already stays.
What it says are words of `STATES`, for the reasons in `access.py`; the address that Hugging Face answers with is signed for
its reader and is a secret as well.
"""

from __future__ import annotations

import hashlib
import http.client
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from . import access
from .makers import MODELS

STATES = {
    "there": "was there already",
    "brought": "brought and checked",
    "refused": "not given out: ask the probe",
    "damaged": "arrived with another hash and was thrown away",
    "failed": "did not arrive, try again",
}
DISK = Path("/tmp/brought")  # of the container
PART = 64 * 2**20  # bytes per request
AT_ONCE = 12  # requests


def bring(model: str) -> dict[str, str]:
    """In a container: {file: a word of STATES}."""
    from modal import Volume

    wanted = MODELS[model]
    DISK.mkdir(exist_ok=True)
    said = {}
    for name, (size, want) in wanted.files.items():
        place = wanted.folder / name
        if place.exists() and place.stat().st_size == size:
            said[name] = "there"
            continue
        try:
            said[name] = _bring(wanted.address(name), size, want, DISK / place.name, place)
        except Exception:  # noqa: BLE001 - its text may hold the token or the signed address
            said[name] = "failed"
    Volume.from_name("r2s-cache").commit()
    return said


def _bring(address: str, size: int, want: str, there: Path, place: Path) -> str:
    source = _source(address)
    if source is None:
        return "refused"
    with there.open("wb") as file:
        file.truncate(size)
    starts = range(0, size, PART)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        list(pool.map(lambda start: _part(source, start, min(start + PART, size), there), starts))
    place.parent.mkdir(parents=True, exist_ok=True)
    half = place.with_name(f".{place.name}.part")
    git = want.startswith("git:")
    digest = hashlib.sha1(b"blob %d\0" % size) if git else hashlib.sha256()
    with there.open("rb") as file, half.open("wb") as out:
        while block := file.read(16 * 2**20):
            digest.update(block)
            out.write(block)
    there.unlink()
    if digest.hexdigest() != want.removeprefix("git:"):
        half.unlink()
        return "damaged"
    shutil.move(half, place)
    return "brought"


def _source(address: str) -> tuple[str, str, bool] | None:
    """(host, path, whether the token has to go along) of where the content really is. The token goes to Hugging Face only."""
    host, path = access.HOST, f"/{address}"
    for _ in range(5):
        line = http.client.HTTPSConnection(host, timeout=30)
        line.request("GET", path, headers={"Authorization": f"Bearer {access.token()}", "Range": "bytes=0-0"})
        answer = line.getresponse()
        line.close()
        if answer.status in (200, 206):
            return host, path, True
        if answer.status not in (301, 302, 303, 307, 308):
            return None
        there = urlsplit(answer.headers["Location"])
        path = there.path + (f"?{there.query}" if there.query else "")
        if there.netloc and there.netloc != access.HOST:
            return there.netloc, path, False
    return None


def _part(source: tuple[str, str, bool], start: int, stop: int, there: Path) -> None:
    host, path, ours = source
    headers = {"Range": f"bytes={start}-{stop - 1}"} | ({"Authorization": f"Bearer {access.token()}"} if ours else {})
    for attempt in range(4):
        try:
            line = http.client.HTTPSConnection(host, timeout=60)
            line.request("GET", path, headers=headers)
            answer = line.getresponse()
            if answer.status not in (200, 206):
                raise ConnectionError(answer.status)
            data = answer.read()
            line.close()
            if len(data) != stop - start:
                raise ConnectionError(len(data))
            with there.open("r+b") as file:
                file.seek(start)
                file.write(data)
            return
        except (OSError, http.client.HTTPException):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main(names: list[str]) -> str:
    from . import probe

    if unknown := [name for name in names if name not in MODELS] or not names:
        return f"which of {', '.join(MODELS)}? {unknown if names else ''}"
    held, state = probe.secret()
    if state != "there":
        return probe.table(held, state, {})
    lines = []
    for name, said in probe.beside_token(bring, names, held, cpu=4, memory=8192, timeout=1200).items():
        lines += [f"{MODELS[name].title}: {file}: {STATES.get(word, STATES['failed'])}" for file, word in said.items()]
    return "\n".join(lines)


if __name__ == "__main__":
    print(main(sys.argv[1:]))
