#!/usr/bin/env python3
"""Download the files of a clip named in data/clips/<clip>/source.json.

    fetch_clip.py                        # the clips there are, their size, licence and how much of each is here
    fetch_clip.py physiq-block-domino
    fetch_clip.py --held-out physiq-block-domino       # take 2 as well: for the exam only

Take 2 of a clip is held out for scoring: its files stay where they are unless they are asked for.

Media stays out of git; its address, size and sha256 are in git. A file that is there already with the right
hash is left alone, one with another hash is named and not replaced. Nothing downloaded is executed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

CLIPS = Path(__file__).resolve().parents[2] / "data" / "clips"


def held_out(path: str) -> bool:
    return re.search(r"take-0*2(?!\d)", path) is not None


def digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(folder: Path, entry: dict) -> str | None:
    """Bring one file here. The reason when that did not work, None when it is here with the right hash."""
    target = (folder / entry["path"]).resolve()
    if not target.is_relative_to(folder.resolve()):
        return f"{entry['path']}: outside the clip's folder"
    there = digest(target)
    if there == entry["sha256"]:
        return None
    if there:
        return f"{entry['path']}: another file is there; move it away first"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "research-client/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        if digest(part) != entry["sha256"]:
            return f"{entry['path']}: the source now serves other content than on {entry['fetched_utc'][:10]}"
        os.replace(part, target)
    except OSError as error:
        return f"{entry['path']}: {error}"
    finally:
        part.unlink(missing_ok=True)
    return None


def main(words: list[str]) -> int:
    whole, names = "--held-out" in words, [word for word in words if word != "--held-out"]
    if not names:
        for file in sorted(CLIPS.glob("*/source.json")):
            source = json.loads(file.read_text())
            here = sum((file.parent / entry["path"]).is_file() for entry in source["files"])
            megabytes = sum(int(entry["size"]) for entry in source["files"]) / 1e6
            licences = ", ".join(sorted({s["licence"]["name"].split(" (")[0] for s in source["sources"]}))
            print(
                f"{file.parent.name:36} {megabytes:6.0f} MB  {here:3} of {len(source['files']):3} files here  {licences}"
            )
        return 0
    failed = []
    for name in names:
        folder = CLIPS / name
        listed = json.loads((folder / "source.json").read_text())["files"]
        entries = [entry for entry in listed if whole or not held_out(entry["path"])]
        with ThreadPoolExecutor(8) as pool:
            problems = [problem for problem in pool.map(partial(fetch, folder), entries) if problem]
        left = f", {len(listed) - len(entries)} of take 2 left out (--held-out)" if len(entries) < len(listed) else ""
        print(f"{name}: {len(entries) - len(problems)} of {len(entries)} files here{left}")
        failed += problems
    print("\n".join(failed), end="\n" if failed else "")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
