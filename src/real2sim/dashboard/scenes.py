"""What lies in `runs/` as scenes: the newest run of each recipe that has both a film and a simulation of it.

A scene is a run, and its id is the name of the run's folder. What belongs to it is found by going back from the film that was drawn:
so neither the stage nor anything that is held out for scoring is ever shown. A run that is broken costs its own line, never the page.
What is said about a scene is in `about`.
"""

from __future__ import annotations

import datetime
import functools
import logging
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Clip, Frames, Poses
from ..core import PROJECT
from ..core.recipe import is_draft
from ..core.store import is_holdout
from . import Trouble, about, drafts, export, jobs, media, notes
from .drafts import progress

LOG = logging.getLogger(__name__)
BESIDE = "evaluate.compare"
NEEDED = {"clip", "frames", "rollout", "scene", "params", "assets", "camera"}
TITLES = {
    "offline": {"en": "Drawn domino", "ko": "그려서 만든 도미노"},
    "domino": {"en": "Domino", "ko": "도미노"},
    "pillow": {"en": "Weight on two pillows", "ko": "베개 위에 놓은 추"},
    "mock-pillow": {"en": "Drawn pillow", "ko": "그려서 만든 베개"},
    "balls": {"en": "Two tennis balls meet", "ko": "마주 굴러와 부딪히는 테니스공"},
    "ball-train": {"en": "A tennis ball rolls into two others", "ko": "나란한 두 공에 굴러가 부딪히는 테니스공"},
    "synthetic-roll": {"en": "A ball rolls into a cup", "ko": "굴러가 컵에 부딪히는 공"},
    "synthetic-bounce": {"en": "A box slides, a ball bounces", "ko": "미끄러지는 상자와 튀는 공"},
    "synthetic-push": {"en": "A pusher shoves a can on its stand", "ko": "받침대째 밀리는 캔"},
    "synthetic-drop": {"en": "A box falls on the edge of a brick", "ko": "벽돌 모서리에 떨어지는 상자"},
}
STOPPING = {"en": "Stopping", "ko": "멈추는 중입니다"}

Record = dict[str, Any]


def listed(runs: Path) -> list[Record]:
    """A card for each scene, for the run that is on its way, and for one of the page's own that did not get through."""
    return list(_cards(runs, jobs.running(runs)))


def described(runs: Path, scene_id: str, today: Record | None = None) -> Record:
    """Everything the page says about a scene. `today`: what `tries.own` has of it, whose numbers count then."""
    folder = _open(runs, scene_id)
    said = _ready(folder) | _said(folder, *_stamps(folder))
    return said | {"facts": about.of_today(said["facts"], today), "drift": today["drift"]} if today else said


def parts(runs: Path, scene_id: str) -> dict[str, Path]:
    """Artifact type -> its directory, for all that the scene's film was made from. "track" is the motion that was measured in the
    film, when somebody followed it."""
    folder = _open(runs, scene_id)
    return dict(_belonging(folder, *_stamps(folder)))


def film(runs: Path, scene_id: str, name: str) -> Path:
    """One of `media.FILES`."""
    its, times = parts(runs, scene_id), [moment["t"] for moment in described(runs, scene_id)["moments"]]
    event = (times[0], times[-1]) if times else None
    return media.file(Clip.load(its["clip"]), Frames.load(its["frames"]), name, event)


def on_its_way(runs: Path, job: str) -> Record:
    """What a run is about that the page has started; how it goes comes with its events."""
    asked = jobs.read(runs, job)
    return {key: asked[key] for key in ("draft", "at_most_usd", "started")} | {
        "title": _title(runs / job, asked["recipe"])
    }


def prepare(runs: Path, made: set[str], over: threading.Event, compute: Callable[[Path, str], object]) -> None:
    """Make the films of the scenes that people know, `compute` them as the engine of today does, and make what is drawn of them, so that nobody
    waits for it; first what the list shows. `made` are the scenes for which that is done, or did not work; `over`: the server ends."""
    new = [card["id"] for card in listed(runs) if card["state"] == "ready" and card["known"] and card["id"] not in made]
    films = ("preview.jpg", "preview.mp4", "both.jpg", "both.mp4")
    works = [(name, functools.partial(film, name=name)) for name in films]
    works += [("numbers", compute), ("3D", lambda runs, scene_id: export.prepare(parts(runs, scene_id)))]
    for what, make in works:
        for scene_id in new:
            if over.is_set():
                return
            try:
                make(runs, scene_id)
            except Exception as error:  # noqa: BLE001 - one that cannot be read holds up no other
                LOG.warning("no %s of %s: %r", what, scene_id, error)
    made.update(new)


def _open(runs: Path, scene_id: str) -> Path:
    folder = runs / scene_id
    if not jobs.ID.fullmatch(scene_id) or _card(folder, *_stamps(folder)) is None:
        raise Trouble(404, "no_such_scene", "There is no such scene.", "그런 장면이 없습니다.")
    return folder


@functools.lru_cache(maxsize=32)
def _said(folder: Path, *stamps: int | None) -> Record:
    record = notes.read(folder / "run.json")
    name, step = _beside(record)
    report = folder / "artifacts" / f"{name}.{next(iter(step['outputs']))}"
    return about.scene(folder.name, report, _belonging(folder, *stamps)) | {"terms": step.get("terms") or []}


@functools.lru_cache(maxsize=32)
def _belonging(folder: Path, *stamps: int | None) -> dict[str, Path]:
    record = notes.read(folder / "run.json")
    refs = _refs(record)
    followed = _followed(folder, record, refs)
    return {kind: _path(folder, record, ref) for kind, ref in refs.items()} | ({"track": followed} if followed else {})


# --- the cards -------------------------------------------------------------------------------------


def _cards(runs: Path, running: str | None) -> Iterator[Record]:
    shown, failed = set(), set()
    for folder in sorted(_folders(runs), key=lambda folder: folder.name.rpartition("-")[2], reverse=True):
        recipe = folder.name.rpartition("-")[0]
        try:
            if folder.name == running:
                yield _job_card(folder, "running") | {"progress": _progress(folder)}
            elif card := _ready(folder):
                if recipe not in shown:
                    shown.add(recipe)
                    yield card
            elif recipe not in shown | failed and _went_wrong(folder):
                failed.add(recipe)
                yield _job_card(folder, "failed")
        except Exception as error:  # noqa: BLE001 - whatever it is, the others are still there
            LOG.warning("%s is left out: %r", folder.name, error)


def _ready(folder: Path) -> Record | None:
    """The card of a scene, with what it is called now: a person can give it another name."""
    card = _card(folder, *_stamps(folder))
    return card and card | {"title": _title(folder, card["recipe"]) if card["known"] else _trial(card)}


def _folders(runs: Path) -> set[Path]:
    return {file.parent for name in ("run.json", "job.json") for file in runs.glob(f"*/{name}")}


def _stamps(folder: Path) -> tuple[int | None, ...]:
    """Others as soon as what is said about a run may be another."""
    return tuple(_changed(folder / name) for name in ("run.json", "job.json"))


def _changed(file: Path) -> int | None:
    try:
        return file.stat().st_mtime_ns
    except OSError:
        return None


@functools.lru_cache(maxsize=4096)
def _card(folder: Path, *stamps: int | None) -> Record | None:
    """None: this run is no scene."""
    try:
        record = notes.read(folder / "run.json")
        refs = _refs(record)
        if not NEEDED <= set(refs) or any(_kept_back(folder, record, ref) for ref in _shown(record, refs)):
            return None
        with np.load(_path(folder, record, refs["frames"]) / "arrays.npz") as drawn:
            if not media.is_film(drawn["t"]):
                return None
        soft = bool(notes.read(_path(folder, record, refs["scene"]) / "scene.json").get("soft"))
        return {
            "id": folder.name,
            "recipe": record["recipe"],
            "kind": "soft" if soft else "rigid",
            "state": "ready",
            "made": record["started"],
            "preview": f"api/scenes/{folder.name}/preview.mp4",
            "still": f"api/scenes/{folder.name}/preview.jpg",
            "can": ["compare", "lab"]
            if soft
            else ["compare", "move", "lab"],  # the browser moves nothing that bends yet
            "known": _known(folder, record["recipe"]),
            "drawn": _origin(record, refs["clip"]) in record["steps"],
            "job": None,
            "progress": None,
        }
    except (OSError, ValueError, LookupError, TypeError, AttributeError, StopIteration) as error:
        LOG.info("%s is no scene: %r", folder.name, error)
        return None


def _job_card(folder: Path, state: str) -> Record:
    job = {"recipe": folder.name.rpartition("-")[0], "started": ""} | _note(folder, "job.json")
    return {
        "id": folder.name,
        "title": _title(folder, job["recipe"]),
        "recipe": job["recipe"],
        "kind": "rigid",
        "state": state,
        "made": job["started"],
        "preview": None,
        "still": None,
        "can": [],
        "known": True,
        "drawn": False,
        "job": folder.name,
        "progress": None,
    }


def _note(folder: Path, name: str) -> Record:
    """What `jobs` wrote beside a run; empty: it wrote nothing, or that cannot be read."""
    return notes.found(folder / name) or {}


def _progress(folder: Path) -> Record | None:
    """In one line: what is done now, and how far it is; None: it is only beginning."""
    try:
        told = progress.told(folder, alive=True)
    except (OSError, ValueError, LookupError, TypeError) as error:
        LOG.warning("%s cannot be read: %r", folder.name, error)
        return None
    if told["state"] == "stopping":
        return {"say": STOPPING, "share": None, "seconds_left": None}
    now = next((step["say"] for step in told["steps"] if step["state"] == "running"), None)
    if now is None or told["left_s"] is None:
        return None
    share = told["seconds"] / max(told["seconds"] + told["left_s"], 1)
    return {"say": now, "share": round(share, 3), "seconds_left": told["left_s"]}


def _went_wrong(folder: Path) -> bool:
    """Whether a job ended without a scene, and nobody wanted it so. That of a draft is not told here: the draft says it, and one can go on
    with that."""
    job = _note(folder, "job.json")
    return bool(job) and job.get("draft") is None and _note(folder, "stopped.json").get("why") != "person"


def _title(folder: Path, recipe: str) -> dict[str, str]:
    words = re.sub("[-_]", " ", recipe).capitalize()
    return _given(folder) or TITLES.get(recipe) or {"en": words, "ko": words}


def _trial(card: Record) -> dict[str, str]:
    """A run that the project made for itself. The name of its recipe says something only to whoever wrote it, so the day stands beside it."""
    then, name = datetime.datetime.fromisoformat(card["made"]).astimezone(), re.sub("[-_]", " ", card["recipe"])
    return {
        "en": f"Trial “{name}”, {then.day} {then:%B}, {then:%H:%M}",
        "ko": f"시험 ‘{name}’, {then.month}월 {then.day}일 {then:%H:%M}",
    }


def _given(folder: Path) -> dict[str, str] | None:
    """What it is called by the draft it was made of; None: there is no such draft, or nobody can read it now."""
    try:
        return drafts.title(folder.name)
    except (OSError, ValueError, LookupError, TypeError) as error:
        LOG.warning("the name of %s cannot be read: %r", folder.name, error)
        return None


def _known(folder: Path, recipe: str) -> bool:
    """Whether a person knows this scene: an example, or one that somebody made of a video. The others are trials of the project."""
    file = PROJECT / "recipes" / f"{recipe}.toml"
    return recipe in TITLES or (folder / "job.json").exists() or (file.exists() and is_draft(file))


# --- what belongs to a scene -----------------------------------------------------------------------


def _refs(record: Record) -> dict[str, str]:
    """Artifact type -> `<step>.<output>`: back from the step that lays the drawn film beside the real one, the nearest of each type.

    `shapes` are the assets that the scene was built from: later ones have the look, and may leave out what only stands around. A simple
    drawer does not ask for the look; the first one of the run is its look all the same."""
    steps, found, line = record["steps"], {}, [_beside(record)[0]]
    for step in line:  # it grows while one goes along it: what was drawn can be made from another of its own type
        for ref in steps[step]["inputs"].values():
            producer, _, output = ref.partition(".")
            found.setdefault(steps[producer]["outputs"][output]["type"] if producer in steps else output, ref)
            line += [producer] if producer in steps and producer not in line else []
    built = steps.get(found.get("scene", "").partition(".")[0], {"inputs": {}})
    made = [
        (its["type"], f"{name}.{output}")
        for name, step in steps.items()
        for output, its in (step.get("outputs") or {}).items()
    ]
    looks = [ref for kind, ref in made if kind == "appearance"]
    besides = {"shapes": built["inputs"].get("assets"), "appearance": looks[0] if looks else None}
    return {kind: ref for kind, ref in besides.items() if ref} | found


def _beside(record: Record) -> tuple[str, Record]:
    """The first step that lays a drawn film beside a real one: that of the take which was fitted. Another take comes later."""
    return next(
        (name, step) for name, step in record["steps"].items() if step["module"] == BESIDE and step.get("outputs")
    )


def _path(folder: Path, record: Record, ref: str) -> Path:
    """Where the runner has linked it: what comes from outside by the name of the input alone."""
    producer = ref.partition(".")[0]
    name = ref if producer in record["steps"] else producer
    return folder / "artifacts" / name.replace("/", "-").replace(":", "-")


def _shown(record: Record, refs: dict[str, str]) -> set[str]:
    return set(refs.values()) | _measured(record, refs)


def _kept_back(folder: Path, record: Record, ref: str) -> bool:
    """Held out for scoring, or not there any more."""
    source, path = record.get("sources", {}).get(ref.partition(".")[0], {}), _path(folder, record, ref)
    return source.get("holdout", False) or is_holdout(path) or not path.exists()


def _origin(record: Record, clip: str) -> str:
    """Where a film comes from: an input of the recipe, or the step that drew it."""
    producer = clip.partition(".")[0]
    while before := record["steps"].get(producer, {"inputs": {}})["inputs"].get("clip"):
        producer = before.partition(".")[0]
    return producer


def _measured(record: Record, refs: dict[str, str]) -> set[str]:
    """All poses of the scene's own take: those that a step read together with this film or this simulation. When none did, those that
    hang on the same film."""
    ours, inputs = {refs["clip"], refs["rollout"]}, [step["inputs"] for step in record["steps"].values()]
    if together := {its["poses"] for its in inputs if "poses" in its and ours & set(its.values())}:
        return together
    hanging, more = set(), {_origin(record, refs["clip"])}
    while more:
        hanging |= more
        needs = {
            name: {ref.partition(".")[0] for ref in step["inputs"].values()} for name, step in record["steps"].items()
        }
        more = {name for name, its in needs.items() if its & hanging} - hanging
    made = [
        (name, output, its)
        for name in hanging
        for output, its in (record["steps"].get(name, {}).get("outputs") or {}).items()
    ]
    return {f"{name}.{output}" for name, output, its in made if its["type"] == Poses.TYPE}


def _followed(folder: Path, record: Record, refs: dict[str, str]) -> Path | None:
    """Of those the ones that see the most: a start is measured in the first pictures alone."""
    paths = [_path(folder, record, ref) for ref in sorted(_measured(record, refs))]
    return max(paths, key=lambda path: _seen(Poses.load(path)), default=None)


def _seen(poses: Poses) -> int:
    return sum(int(np.isfinite(pos).all(1).sum()) for pos in poses.pos.values())
