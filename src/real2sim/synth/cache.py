"""Generated clips, each made once on this computer. Imports neither MuJoCo nor OpenGL.

A clip lies in the cache that all copies of the project share, named by a hash of what shapes it. The project has a link
to it in `.cache/synth/`: a path that a Modal job can be given and under which `cached` finds the clip there.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ..contract import media
from .truth import Truth

HERE = Path(__file__).resolve().parent
LINKS = HERE.parents[2] / ".cache" / "synth"
# Files here and in the contract that do not shape a clip.
OTHERS = {
    "__init__.py",
    "against.py",
    "cache.py",
    "film.py",
    "image.py",
    "module.py",
    "modules.py",
    "oracle.py",
    "truth.py",
}


def cached(scene: str, **arguments: Any) -> Truth:
    """`make(scene, ..., **arguments)` at the first call, the same directory afterwards. A change of the generator, of
    the contract or of the engine makes a new one. Several processes may ask at once: one makes it, the others wait."""
    link = LINKS / f"{scene}-{_key(scene, arguments)}"
    if not link.exists():
        shared = media.cache_dir() / "synth"
        shared.mkdir(parents=True, exist_ok=True)
        with (shared / f".{link.name}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (shared / link.name).exists():
                from .generate import make

                with tempfile.TemporaryDirectory(dir=shared, prefix=".part-") as part:
                    make(scene, Path(part) / "clip", **arguments)
                    os.replace(Path(part) / "clip", shared / link.name)
        LINKS.mkdir(parents=True, exist_ok=True)
        fresh = link.with_name(f".{link.name}.{os.getpid()}")
        fresh.symlink_to(shared / link.name)
        os.replace(fresh, link)  # there may be a link to a clip that was deleted
    return Truth(link)


def _key(scene: str, arguments: dict[str, Any]) -> str:
    files = [*HERE.glob("*.py"), *(HERE.parent / "contract").glob("*.py")]
    engine = (HERE.parent / "engines" / "mujoco").glob("*.py")
    digest = hashlib.sha256()
    for file in sorted([*(f for f in files if f.name not in OTHERS), *engine]):
        digest.update(file.read_bytes())
    digest.update(json.dumps([scene, arguments, version("mujoco")], sort_keys=True, default=asdict).encode())
    return digest.hexdigest()[:12]
