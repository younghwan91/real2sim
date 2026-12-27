"""The stage: where the areas hand each other their results on real clips.

    runs/stage/<clip>/<type>/<NNN>/      an artifact; note.json says who made it, from what, when and how good it is
    runs/stage/<clip>/<type>/LATEST      the number of the newest one
    runs/stage/<clip>/<type>/LATER.json  {number: what became known about it after it was published}

`runs/` is one directory for all copies of the project. What is published is never changed and no number is used
twice, so a path stays good. A recipe takes the newest one with `poses = "stage:domino/poses"` and a certain one with
`poses = "stage:domino/poses/003"`. The newest ones do not always belong together: `mixed` finds that out.
"""

from __future__ import annotations

import datetime
import fcntl
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from . import runs
from .store import NOTE, artifact_type, check_unchanged, is_holdout

LATER = "LATER.json"
WORLD = {"camera", "assets", "poses", "scene", "rollout"}  # they share one camera, one scale and one origin


def publish(
    clip: str,
    artifact: str | Path,
    maker: str = "",
    note: dict[str, Any] | None = None,
    made_from: dict[str, str | Path] | None = None,
) -> Path:
    """Copy an artifact to the stage and make it the newest of its type.

    A result of a run, given by its path in the run's folder, knows its maker and what it was made from, and brings the
    notes of its step along; for anything else say who or what made it. `note` adds numbers that say how good it is.

    `made_from={"camera": "001", "assets": "005"}` names the numbers it was made from; those of another clip are
    written "domino/camera/001". Without them nobody notices when it is used beside another camera. Publish what was
    solved together camera first, and name that camera for the rest.

    Licences that reach results go along under `terms`: those of the result and those of everything it was made from.
    """
    given, artifact = Path(artifact).absolute(), Path(artifact).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", clip) or not artifact.is_dir():
        raise ValueError(f"publish needs a clip name and an artifact directory, got {clip!r} and {artifact}")
    kind = artifact_type(artifact)
    kind.load(artifact)
    step = artifact.parent / "step.json"
    record = json.loads(step.read_text()) if step.is_file() else {}
    if record:
        check_unchanged(artifact, record["outputs"][artifact.name]["key"])
    if not maker and not record:
        raise ValueError(f"{artifact} is not the result of a run: say who made it")
    bound = [*binding(record.get("notes", {}), note or {}), *_run_terms(given, record.get("key")), *terms(artifact)]
    note = record.get("notes", {}) | (note or {})
    said = made_from or note.get("from") or {}
    named = _places(clip, said)
    if said and not named:
        raise ValueError(f'say what it was made from as made_from={{"camera": "001"}}, not {said!r}')
    origins = (_of_run(given, kind.TYPE, record["key"]) if record else {}) | named
    for place in origins.values():
        if not (runs() / "stage" / place / NOTE).is_file():
            raise LookupError(f"{artifact} was made from {place}, which is not on the stage")
    marks = {
        "maker": maker or record["module"],
        "key": record.get("key"),
        "time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "holdout": bool(note.get("holdout")) or is_holdout(artifact) or is_held_out(clip),
        "from": origins,
    }
    if bound := sorted({*bound, *(text for place in origins.values() for text in terms(at(place)))}):
        marks["terms"] = bound
    note = marks | note | marks  # they come first, and a note of the same name does not replace them
    folder = runs() / "stage" / clip / kind.TYPE
    part = folder / f".{uuid.uuid4().hex}.part"
    shutil.copytree(artifact, part, ignore=shutil.ignore_patterns(NOTE))
    (part / NOTE).write_text(json.dumps(note, indent=1, ensure_ascii=False) + "\n")
    with open(folder / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = 1 + max((int(p.name) for p in folder.iterdir() if p.name.isdigit()), default=-1)
        target = part.rename(folder / f"{number:03d}")
        newest = folder / ".LATEST.part"
        newest.write_text(f"{target.name}\n")
        os.replace(newest, folder / "LATEST")
    return target


def learnt(place: str, **said: Any) -> Path:
    """Writes down what became known about something after it was published, such as a licence that nobody had noted. What is published
    stays as it is; this goes into a file beside it."""
    path = at(place)
    file, part = path.parent / LATER, path.parent / ".LATER.part"
    with open(path.parent / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        table = json.loads(file.read_text()) if file.is_file() else {}
        table[path.name] = table.get(path.name, {}) | said
        part.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n")
        os.replace(part, file)
    return file


def terms(path: Path) -> list[str]:
    """The licences that bind what lies at a path: the artifact names them, its note on the stage, what was `learnt` about it, or any of
    these for something on the stage that it was made from."""
    found, ways = [], [path.resolve()]
    for way in ways:  # grows on the way
        found += [json.loads(file.read_text()) for file in way.glob("*.json")] if way.is_dir() else []
        if _is_staged(way):
            later = way.parent / LATER
            found.append(json.loads(later.read_text()).get(way.name, {}) if later.is_file() else {})
            ways += [origin for origin in map(Path.resolve, _origins(way)) if origin not in ways]
    return binding(*(its for its in found if isinstance(its, dict)))


def binding(*notes: dict[str, Any]) -> list[str]:
    """What stands in these notes under `terms`, a text or several. One whose first word is "none" binds nothing."""
    found: set[str] = set()
    for said in (its.get("terms", ()) for its in notes):
        found |= {said} if isinstance(said, str) else set(said)
    return sorted(text for text in found if text and not re.match(r"none\b", text))


def _run_of(artifact: Path) -> dict[str, Any]:
    """The record of the run in whose folder a result lies."""
    record = next((file for folder in artifact.parents[:2] if (file := folder / "run.json").is_file()), None)
    return json.loads(record.read_text()) if record else {}


def _run_terms(artifact: Path, key: str | None) -> list[str]:
    rows = _run_of(artifact).get("steps", {}).values() if key else ()
    return [text for row in rows if row.get("key") == key for text in row.get("terms", ())]


def _of_run(artifact: Path, kind: str, key: str) -> dict[str, str]:
    """What a result was made from, by the record of the run in whose folder it lies: what the recipe took from the stage,
    and what the steps before it made, as far as that has been published."""
    run = _run_of(artifact)
    if not run:
        return {}
    published: dict[str, dict[str, Path]] = {}  # key of a step -> type -> the newest it has on the stage
    for note in sorted((runs() / "stage").glob(f"*/*/[0-9]*/{NOTE}")):
        published.setdefault(json.loads(note.read_text()).get("key"), {})[note.parts[-3]] = note.parent
    found: list[tuple[str, Path]] = []  # with its name in the recipe
    names = [name for name, row in run["steps"].items() if row.get("key") == key]
    for name in names:  # grows on the way: the step, what it reads, what that was made from
        if name in run["sources"]:
            found.append((name, Path(run["sources"][name]["path"]).resolve()))
            continue
        row = run["steps"][name]
        names += sorted({ref.rpartition(".")[0] for ref in row["inputs"].values()} - set(names))
        for its, path in published.get(row["key"], {}).items():
            if row["key"] != key or (its == "camera" and kind != "camera"):  # what it was solved with names the camera
                found.append((name, path))
    origins: dict[str, str] = {}
    for name, path in found:
        its = path.parts[-2]
        if _is_staged(path) and _place(path) not in origins.values():
            origins[f"{name}.{its}" if its in origins else its] = _place(path)
    return origins


def at(place: str) -> Path:
    """The artifact that is on the stage as `<clip>/<type>/<NNN>`, or the newest one as `<clip>/<type>`."""
    path = runs() / "stage" / place
    if (path / "LATEST").is_file():
        path /= (path / "LATEST").read_text().strip()
    if not (path / NOTE).is_file():
        raise LookupError(f"nothing is on the stage as {place}")
    return path


def latest(clip: str, kind: str) -> Path:
    return at(f"{clip}/{kind}")


def mixed(taken: dict[str, Path]) -> list[tuple[str, str]]:
    """(name, why) for what was made from another camera, assets, poses or scene than the recipe takes beside it.

    Newer assets or poses may stand in for the older ones that they were made from: a new look or a closer track moves
    nothing. A new camera moves everything.
    """
    staged = {name: path.resolve() for name, path in taken.items()}
    staged = {name: path for name, path in staged.items() if _is_staged(path) and path.parts[-2] in WORLD}
    found = []
    for name, path in staged.items():
        for origin in _origins(path):
            beside = sorted({other for other in staged.values() if other.parent == origin.parent})
            if path.parent != origin.parent and beside and origin not in _with_older(beside):
                others, wanted = " and ".join(map(_place, beside)), _place(origin)
                text = f"{_place(path)} was made from {wanted}, but the recipe takes {others}; stage:{wanted} would fit"
                found.append((name, text))
    return found


def _with_older(paths: list[Path]) -> list[Path]:
    """These, and of assets and poses also the older ones that they were made from."""
    found = list(paths)
    for path in found:  # grows on the way
        if path.parts[-2] in ("assets", "poses"):
            found += [older for older in _origins(path) if older.parent == path.parent and older not in found]
    return found


def _origins(artifact: Path) -> list[Path]:
    """What an artifact on the stage was made from, as far as its note says so."""
    note = artifact / NOTE
    said = json.loads(note.read_text()).get("from") if note.is_file() else None
    return [artifact.parents[2] / place for place in _places(artifact.parts[-3], said or {}).values()]


def _places(clip: str, said: dict[str, str | Path] | str) -> dict[str, str]:
    """What something was made from, each as `<clip>/<type>/<NNN>`: the one way `publish` writes it. Before that some
    notes said {"camera": "001"}, others {"camera": "camera/001"} or "clip 000, masks 003"."""
    if isinstance(said, str):
        said = dict(re.findall(r"(\w+)[ /](\d{3})", said))
    parts = {kind: Path(str(number)).parts[-3:] for kind, number in said.items()}
    return {kind: "/".join([*(clip, kind)[: 3 - len(its)], *its]) for kind, its in parts.items()}


def _is_staged(path: Path) -> bool:
    return path.parts[-4:-3] == ("stage",) and (path / NOTE).is_file()


def _place(path: Path) -> str:
    return "/".join(path.parts[-3:])


def is_held_out(clip: str) -> bool:
    """Whether the clip of this name is held out, and with it everything on the stage below that name."""
    try:
        return is_holdout(latest(clip, "clip"))
    except LookupError:
        return False


def published() -> list[tuple[str, dict[str, Any]]]:
    """(`<clip>/<type>/<NNN>`, its note) of the newest artifact of every clip and type."""
    root = runs() / "stage"
    found = [latest(*file.parent.relative_to(root).parts) for file in sorted(root.glob("*/*/LATEST"))]
    return [(path.relative_to(root).as_posix(), json.loads((path / NOTE).read_text())) for path in found]
