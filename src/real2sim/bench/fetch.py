"""Brings the small files of GAUGE's rigid and foam tasks to `data/clips/gauge-*`: trajectories, metadata, meshes, no videos.

    uv run python -m real2sim.bench.fetch gauge-turntable gauge-slope-contact

GAUGE (Wang et al., arXiv 2608.05948), dataset InternRobotics/GAUGE-Dataset on Hugging Face, licence MIT, not gated. Every file is
taken at one pinned commit, anonymously, and its hash is compared with the one the host lists. Nothing downloaded is ever run.
Local names have underscores for the spaces of the source. A folder that exists is left alone.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .data import CLIPS

REVISION = "033bbe0ecc5283128cae590c447875066847f298"
HOST = "https://huggingface.co"
REPOSITORY = "datasets/InternRobotics/GAUGE-Dataset"
PREFIX = f"{HOST}/{REPOSITORY}/resolve/{REVISION}/"
FOAM = {  # clip folder: the task's name in `data/deformable` and in `metadata/deformable`
    "gauge-foam-compression": ("foam compression", "foam compressing"),
    "gauge-foam-stretching": ("foam stretching", "foam stretching"),
    "gauge-foam-bending": ("foam bending", "foam bending"),
    "gauge-foam-shearing": ("foam shearing", "foam shearing"),
}
FOLDERS = {  # clip folder: the task's name at the source, the meshes it needs
    "gauge-slope-slider": ("slope slider", ["cube", "board"]),
    "gauge-turntable": ("turntable", ["cube", "plate"]),
    "gauge-slope-contact": ("slope contact", ["teh", "tehC"]),
    "gauge-nonsmooth-contact": (
        "nonsmooth contact",
        ["wedge", "pyramid", "squarebase", "tribase", *(f"squarebase_{k}" for k in range(5)), "tribase_0", "tribase_1"],
    ),
    "gauge-bouncing-ball": ("bouncing ball", []),
}
ELSEWHERE = "data/rigid/slope slider/json/plastic/task-2/"  # in data/clips/gauge-slope-slider-plastic-task2


def _open(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "research-client/0.1"}), timeout=60
            ) as reply:
                return reply.read()
        except OSError:
            if attempt == 2:
                raise
    raise AssertionError


def _listing(path: str, deep: bool = True) -> list[dict[str, Any]]:
    """All files below a path of the dataset: name, size and hash as the host has them."""
    url = f"{HOST}/api/{REPOSITORY}/tree/{REVISION}/{urllib.parse.quote(path)}?recursive={str(deep).lower()}&limit=1000"
    found = json.loads(_open(url))
    if len(found) == 1000:
        raise RuntimeError(f"{path} has more files than one page of the listing")
    return [f for f in found if f["type"] == "file"]


def _get(file: dict[str, Any], folder: Path) -> dict[str, Any]:
    data = _open(url := PREFIX + urllib.parse.quote(file["path"]))
    if "lfs" in file:
        kind, same = "hugging face lfs sha256", hashlib.sha256(data).hexdigest() == file["lfs"]["oid"]
    else:
        kind = "hugging face git blob id"
        same = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == file["oid"]
    if not same or len(data) != file["size"]:
        raise RuntimeError(f"{file['path']} is not the file the host lists")
    name = file["path"].replace(" ", "_")
    target = folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {
        "path": name,
        "source": "gauge",
        "url": url,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "fetched_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "http_status": 200,
        "remote_check": f"{kind}: match",
    }


def fetch(clip: str) -> Path:
    """The clip's folder, complete, with `source.json` beside the files as the other clips have it."""
    kind = "deformable" if clip in FOAM else "rigid"
    task, about = FOAM[clip] if clip in FOAM else (FOLDERS[clip][0],) * 2
    meshes = [] if clip in FOAM else FOLDERS[clip][1]
    folder = CLIPS / clip
    if folder.exists():
        return folder
    wanted = {"README.md", f"metadata/{kind}/{about}.json", *(f"assets/obj/{m}.obj" for m in meshes)}
    listed = _listing("", deep=False) + _listing(f"metadata/{kind}") + _listing("assets/obj")
    files = [f for f in listed if f["path"] in wanted]
    trials = [f for f in _listing(f"data/{kind}/{task}/json") if re.search(r"/\d+\.json$", f["path"])]
    files += [f for f in trials if not f["path"].startswith(ELSEWHERE)]
    missing = wanted - {f["path"] for f in files}
    if missing:
        raise RuntimeError(f"not in the dataset: {', '.join(sorted(missing))}")
    part = CLIPS / f".{clip}.part"
    shutil.rmtree(part, ignore_errors=True)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda f: _get(f, part), files))
    (part / "source.json").write_text(json.dumps(_source(clip, task, got), indent=2, ensure_ascii=False) + "\n")
    return part.rename(folder)


def _source(clip: str, task: str, files: list[dict[str, Any]]) -> dict[str, Any]:
    today = datetime.datetime.now(datetime.UTC).date().isoformat()
    return {
        "clip": clip,
        "title": f"GAUGE {task}: motion-capture trajectories of all trials, task metadata and meshes, no videos",
        "date_fetched": today,
        "fetched_with": "python -m real2sim.bench.fetch",
        "sources": [
            {
                "id": "gauge",
                "name": "GAUGE dataset (Hugging Face InternRobotics/GAUGE-Dataset)",
                "page": f"{HOST}/{REPOSITORY}",
                "url_prefix": PREFIX,
                "revision": REVISION,
                "revision_note": "pinned commit, the same as in gauge-slope-slider-plastic-task2",
                "licence": {
                    "name": "MIT",
                    "statement": "license: mit",
                    "statement_url": f"{HOST}/{REPOSITORY}/blob/{REVISION}/README.md (front matter; README.md here is a copy)",
                    "statement_read": today,
                },
            }
        ],
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(f["size"] for f in files),
        "derived_files": [{"path": "source.json", "made_by": "python -m real2sim.bench.fetch"}],
        "not_fetched": [{"what": "videos", "why": "the score needs the motion capture only"}],
        "notes": ["Local paths have underscores where the source has spaces; `url` keeps the original name."],
    }


if __name__ == "__main__":
    for name in sys.argv[1:] or [*FOLDERS, *FOAM]:
        print(fetch(name))
