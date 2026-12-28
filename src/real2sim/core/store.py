"""Results on disk, one directory each, named by a hash of everything that decides them.

    <root>/<module>/<key>/<output>/...    the artifacts
    <root>/<module>/<key>/step.json       what ran and what it cost, or why it refused

A result is written elsewhere and renamed into place once it is complete, so nobody reads half of one. When two
processes compute the same key, the first to finish wins and the other takes its result. Nothing here is ever
changed after that; deleting any directory is safe between runs.

An artifact's own key hashes its files. A step's key hashes the keys of its inputs, so when a step runs again and
its output comes out the same, nothing after it runs again.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..contract import SPEC, TYPES, Archive, Artifact, Clip, Module, media

PACKAGE = Path(__file__).resolve().parents[1]
NOTE = "note.json"  # what the stage says about an artifact; it lies in its directory but is no part of it
HOLDOUT = "-holdout"  # ends the key of an artifact that is held out, or made from one that is


def default_root() -> Path:
    """Shared by every copy of the project on this machine: keys hash the source, so copies cannot mix results."""
    return Path(os.environ.get("R2S_STORE") or media.cache_dir() / "store")


def digest(file: Path) -> str:
    with open(file, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _hash(root: Path, files: Iterable[Path]) -> str:
    names = sorted(file.relative_to(root).as_posix() for file in files)
    return hashlib.sha256("".join(f"{digest(root / name)}  {name}\n" for name in names).encode()).hexdigest()


def content_key(directory: Path) -> str:
    """Key of an artifact: the names and bytes of its files."""
    return _hash(directory, (p for p in directory.rglob("*") if p.is_file() and p != directory / NOTE))


def check_unchanged(directory: Path, key: str) -> None:
    """Links in `runs/` lead into the store, and a module can write into its inputs: refuse what is no longer the same."""
    if content_key(directory) != key.removesuffix(HOLDOUT):
        raise ValueError(f"{directory} was changed after it was made: delete {directory.parent} and run again")


def is_source(path: Path) -> bool:
    """Whether a path inside a package counts as its source: everything but byte code and hidden files."""
    return not any(part == "__pycache__" or part.startswith(".") for part in path.parts)


def _belongs(file: Path, place: Path) -> bool:
    """Whether a file is part of an area. One that lies in it and has a `modules.py` of its own is another area."""
    if file == place:
        return True
    around = next((folder for folder in file.parents if folder == place or (folder / "modules.py").is_file()), None)
    return around == place


def _places(mod: Module, params: dict[str, Any], image: str) -> list[Path]:
    """The code that decides the result: the module's area, the contract, the areas it `uses`, those whose images it runs
    in, and the base image, which names the versions of the packages, here as well."""
    file = Path(sys.modules[mod.fn.__module__].__file__).resolve()
    own = next((p for p in file.parents if PACKAGE in p.parents and (p / "modules.py").is_file()), file)
    areas = [area.format(**{**mod.params, **params}) for area in ("contract", *mod.uses)]
    areas += sorted({image, mod.items.image if mod.items else image} - {"base"})
    places = [PACKAGE / area.replace(".", "/") for area in areas]
    for area, place in zip(areas, places, strict=True):
        if not place.is_dir():
            raise LookupError(f"{mod.name} depends on the area {area}, and there is none")
    return [own, *places, PACKAGE / "core" / "image.py"]


def code_key(mod: Module, params: dict[str, Any], image: str) -> str:
    return hashlib.sha256("".join(map(_code, _places(mod, params, image))).encode()).hexdigest()


def not_covered(mod: Module, params: dict[str, Any], image: str, files: set[Path] | None = None) -> list[str]:
    """Those of these files of the package with which no key of the step would change. None: all that this process has loaded."""
    covered = [PACKAGE / "core", *_places(mod, params, image)]
    if files is None:
        loaded = [getattr(m, "__file__", None) for name, m in list(sys.modules.items()) if name.startswith("real2sim.")]
        files = {Path(file).resolve() for file in loaded if file}
    files -= {parent / "__init__.py" for place in covered for parent in place.parents}  # such as engines/__init__.py
    alien = [file for file in files if not any(_belongs(file, place) for place in covered)]
    return sorted(file.relative_to(PACKAGE).as_posix() for file in alien)


def _code(place: Path) -> str:
    if place.is_file():  # a module outside the project's areas, in a test
        return digest(place)
    files = (p for p in place.rglob("*") if p.is_file() and is_source(p.relative_to(place)))
    return _hash(place, (p for p in files if _belongs(p, place)))


def step_key(mod: Module, params: dict[str, Any], image: str, seed: int, inputs: dict[str, str]) -> str:
    """`inputs` maps input names to artifact keys, `params` holds what differs from the defaults."""
    parts = [SPEC, mod.name, code_key(mod, params, image), {**mod.params, **params}, seed, inputs]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def file_type(path: Path) -> type[Artifact]:
    """What a file from outside becomes, whether it is here or not."""
    return Archive if path.suffix.lower() == ".zip" else Clip


def artifact_type(path: Path) -> type[Artifact]:
    """What a path from outside is: a file is a video or a zip, a directory is an artifact saved earlier."""
    if path.is_file():
        return file_type(path)
    found = [kind for name, kind in TYPES.items() if (path / f"{name}.json").is_file()]
    if len(found) != 1:
        why = "" if path.exists() else ": nothing is there (runs/stage is not in git)"
        raise ValueError(f"{path} is neither a file nor an artifact directory{why}")
    return found[0]


def is_holdout(directory: Path) -> bool:
    """Whether an artifact is held out for scoring, or made from one that is: the clip itself says so, or its note
    on the stage, or its step in the store."""
    marks = (directory / "clip.json", directory / NOTE, directory.resolve().parent / "step.json")
    return any(json.loads(file.read_text()).get("holdout") for file in marks if file.is_file())


@dataclass(frozen=True)
class Entry:
    path: Path
    record: dict[str, Any]  # step.json; `outputs` maps names to {"type", "key"}


class Store:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or default_root()).resolve()

    def load(self, module: str, key: str) -> Entry | None:
        path = self.root / module / key
        try:
            return Entry(path, json.loads((path / "step.json").read_text()))
        except FileNotFoundError:
            return None

    @contextmanager
    def workdir(self) -> Iterator[Path]:
        """A scratch directory on the store's file system, deleted afterwards."""
        path = self.root / ".tmp" / uuid.uuid4().hex
        path.mkdir(parents=True)
        try:
            yield path
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def commit(self, made: Path, module: str, key: str, outputs: Iterable[str], record: dict[str, Any]) -> Entry:
        """Move the directory `made`, which holds the outputs, into the store. `record` completes step.json."""
        table = {name: {"type": artifact_type(made / name).TYPE, "key": content_key(made / name)} for name in outputs}
        record = {"module": module, "key": key, "outputs": table, "refusal": None, **record}
        (made / "step.json").write_text(json.dumps(record, indent=1) + "\n")
        target = self.root / module / key
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            made.rename(target)
        except OSError:  # the target exists: another process was first
            if not (target / "step.json").exists():
                raise
        entry = self.load(module, key)
        assert entry is not None
        return entry

    def add_source(self, path: Path, holdout: bool = False) -> Entry:
        """Bring in an artifact from outside, keyed by its bytes. A video becomes the `Clip` of the whole file, a zip an `Archive`."""
        kind = artifact_type(path)
        key = (digest(path) if path.is_file() else content_key(path)) + (HOLDOUT if holdout else "")
        found = self.load("source", key)
        if found:
            return found
        with self.workdir() as work:
            target = work / "made" / kind.TYPE
            if path.is_file():
                (_clip if kind is Clip else _archive)(path, key, work).save(target)
            else:
                shutil.copytree(path, target)
                (target / NOTE).unlink(missing_ok=True)
            value = kind.load(target)
            if holdout and kind is Clip and not value.holdout:
                value.holdout = True
                value.save(target)
            record = {"path": str(path), "holdout": holdout}
            return self.commit(work / "made", "source", key, [kind.TYPE], record)


def _archive(file: Path, sha256: str, work: Path) -> Archive:
    return Archive(_named(file, work / "archive.zip"), {"sha256": sha256.removesuffix(HOLDOUT)})


def _named(file: Path, link: Path) -> Path:
    """One name for all, so that the artifact depends on the bytes alone."""
    link.symlink_to(file.resolve())
    return link


def _clip(video: Path, sha256: str, work: Path) -> Clip:
    try:
        timed = media.timed(video, work / "timed.mp4")
        info = media.probe(timed)
    except (subprocess.CalledProcessError, LookupError) as error:
        raise ValueError(f"{video} is not a readable video") from error
    link = _named(timed, work / f"video{timed.suffix.lower()}")
    size = (info["width"] // 2 * 2, info["height"] // 2 * 2)
    return Clip(link, size, info["times"], source={"sha256": sha256.removesuffix(HOLDOUT)})
