"""The benchmark's files of one view: names, public addresses, and the sealed folder in which its second take is opened.

Physics-IQ, Motamed et al. 2025 (arXiv 2501.09038), © 2024 DeepMind Technologies Limited, films and masks CC BY 4.0. Every scene was
filmed twice from three places. The first 3 seconds of the first take are shown, the 5 after them are asked for.

Physics-IQ Verified, Rädsch et al. 2026 (arXiv 2606.18943), scores the same scenes in a better way and has cleaned many films of what is
not the event, such as a gripper that comes back. Its films are behind a login and stay out. By its public list, 50 of the 66 scenes have
files that differ from the first release, which is public. Those of `weight-on-pillow` are the same byte for byte, so that a score made
from the public files is the Verified one. `Takes.verified` says at every run whether that is so.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ..contract import Refused
from . import image

BUCKET = "https://storage.googleapis.com/physics-iq-benchmark/"
VIEWS = ("left", "center", "right")
FPS, SHOWN, ASKED = 30, 90, 150  # frames 0 to 89 of the first take are the input, 90 to 239 are to be predicted
_PARTS = {  # what: folder, name in the file's name, take
    "shown": ("split-videos/conditioning", "conditioning-videos", "1"),
    "first": ("split-videos/testing", "testing-videos", "1"),
    "second": ("split-videos/testing", "testing-videos", "2"),
    "first_mask": ("video-masks/real", "video-masks", "1"),
    "second_mask": ("video-masks/real", "video-masks", "2"),
}


@dataclass(frozen=True)
class Takes:
    shown: Path  # the input
    first: Path  # what the two takes did next, each with the benchmark's mask of what moved
    second: Path
    first_mask: Path
    second_mask: Path
    name: str  # how the benchmark wants the film called that goes on from `shown`
    verified: bool  # whether these are the files of Physics-IQ Verified


def names(scene: str, view: str, listed: str) -> dict[str, str]:
    """Where the files of a view lie in the bucket, by the benchmark's own list of its films."""
    film = rf"(?m)^(\d{{4}})_perspective-{re.escape(view)}_take-(\d)_trimmed-{re.escape(scene)}\.mp4"
    number = {take: n for n, take in re.findall(film, listed)}
    if len(number) != 2:
        raise Refused("no_such_scene", f"the benchmark has no {scene!r} seen from {view!r}")
    return {
        what: f"{folder}/30FPS/{number[take]}_{kind}_30FPS_perspective-{view}_take-{take}_trimmed-{scene}.mp4"
        for what, (folder, kind, take) in _PARTS.items()
    }


@contextlib.contextmanager
def sealed() -> Iterator[Path]:
    """The one place where a second take may lie: the disk of a container, which ends with it. Not this computer, and no volume."""
    if "MODAL_TASK_ID" not in os.environ:
        raise Refused("not_sealed", "the second take is the exam: it is opened inside a container only")
    folder = Path(tempfile.mkdtemp(prefix="sealed-", dir="/tmp"))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def fetch(scene: str, view: str, folder: Path) -> Takes:
    """`folder` is a `sealed` one."""
    where = names(scene, view, Path(image.CODE, "descriptions/descriptions_original.csv").read_text())
    with ThreadPoolExecutor(len(where)) as pool:
        got = pool.map(lambda name: download(BUCKET + name, folder / Path(name).name), where.values())
        here = dict(zip(where, got, strict=True))
    listed = json.loads(Path(image.LIST).read_text())
    same = all(hashlib.sha256(here[what].read_bytes()).hexdigest() == listed.get(name) for what, name in where.items())
    number, _, _, place, _, film = here["shown"].name.split("_")
    return Takes(**here, name=f"{number}_{place}_{film}", verified=same)


def download(url: str, target: Path) -> Path:
    request = urllib.request.Request(url, headers={"User-Agent": "research-client/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
        shutil.copyfileobj(response, out)
    return target
