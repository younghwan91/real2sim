"""The image `bench`: `base` with GAUGE's recordings, metadata and meshes at /data/clips, where `data.CLIPS` points there.

They come from `data/clips/gauge-*` of this computer (`python -m real2sim.bench.fetch`). The one video among them stays here: it
shows a person.
"""

from pathlib import Path

import modal

from ..core import image as base
from .data import CLIPS


def build() -> modal.Image:
    return base.build().add_local_dir(CLIPS, "/data/clips", ignore=lambda path: not _sent(Path(path)))


def _sent(path: Path) -> bool:
    return path.parts[0].startswith("gauge-") and path.suffix in (".json", ".obj")
