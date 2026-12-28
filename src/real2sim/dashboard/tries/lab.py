"""A scene as those who try things out on it need it, and where they keep what they found.

    <cache>/dashboard/tries/<scene>/<try>/asked.json       {"changes"}, as `changes.plain` gives them
                                         /scene /params /assets   what the engine was given; what is missing here is the scene's own
                                         /rollout          what it computed
                                         /done.json        {"state": "done" | "failed", "seconds", "why", "facts", "against"}
                                   /<sweep>.json           {"changes", "vary", "own", "tries": [{"id", "value"}]}
                                   /names.json             {id: name}, what somebody wants to find again
                                   /pace.json              s that the last runs took
                                   /luck-<key>.json        see `Ruler.luck`

A try is named by a hash of all that decides it, so the same change of the same scene is computed once.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ...contract import Assets, Camera, Params, Poses, Rollout, Scene
from ...core.store import content_key, is_holdout
from .. import export, kept, scenes
from .changes import Case, standing_apart
from .measures import Ruler
from .words import Say

HERE = Path(__file__).resolve().parents[2]
CODE = ("contract", "engines/mujoco", "evaluate", "scene", "dashboard/tries")  # what decides a result besides the scene
ENGINE = "mujoco"  # the only one that computes on any computer
PACES = 8  # so many runs back the pace is remembered


@dataclass(frozen=True)
class Lab:
    id: str
    parts: Mapping[str, Path]  # artifact type -> directory, of the scene
    case: Case
    ruler: Ruler
    engine: str  # name@version, that of the run that is shown
    seconds: float  # that it took
    usd: float  # that it cost
    terms: tuple[str, ...]
    key: str  # of everything but the change

    @property
    def folder(self) -> Path:
        return kept("tries", self.id)

    @property
    def here(self) -> bool:
        """Whether the scene's own engine computes on this computer."""
        return self.engine.partition("@")[0] == ENGINE


def lab(runs: Path, scene: str) -> Lab:
    """The scene of a finished run. Asked for again it is there at once, unless the run has changed."""
    scenes.parts(runs, scene)  # refuses what is no scene
    return _lab(runs, scene, (runs / scene / "run.json").stat().st_mtime_ns)


@functools.lru_cache(maxsize=8)
def _lab(runs: Path, scene: str, _: int) -> Lab:
    parts, said = scenes.parts(runs, scene), scenes.described(runs, scene)
    record = json.loads((runs / scene / "run.json").read_text())
    camera = Camera.load(parts["camera"])
    room = {its["id"]: np.array(its["solid"]) for its in export._room(parts, camera) if its["solid"]}
    made = (kind.load(parts[kind.TYPE]) for kind in (Scene, Params, Assets))
    case = standing_apart(Case(*made, _names(said["things"]), room))
    track = parts.get("track") or _followed(runs / scene, record)
    ruler = Ruler(case, camera, Poses.load(track) if track else None)
    engine = json.loads((parts["rollout"] / "rollout.json").read_text())["engine"]
    step = record["steps"].get(parts["rollout"].name.partition(".")[0], {})
    made_of = [content_key(parts[name].resolve()) for name in ("scene", "params", "assets")]
    key = hashlib.sha256(json.dumps([made_of, track and content_key(track.resolve()), _code()]).encode()).hexdigest()
    took = float(step.get("seconds") or 0), float(step.get("cost_usd") or 0)
    return Lab(scene, parts, case, ruler, engine, *took, tuple(said["terms"]), key)


def _names(things: list[dict[str, Any]]) -> dict[str, Say]:
    """`the purple block` where the label says only `purple` and there are more blocks."""
    kinds = [thing["surface"] for thing in things]
    made = {}
    for thing in things:
        label, kind = dict(thing["label"]), thing["surface"].replace("_", " ")
        if kinds.count(thing["surface"]) > 1 and kind not in label["en"]:
            label = {"en": f"{label['en']} {kind}", "ko": f"{label['ko']} {scenes.WORDS.get(kind, kind)}"}
        made[thing["id"]] = label
    return made


def _followed(folder: Path, record: dict[str, Any]) -> Path | None:
    """Where a tracker saw the things of this take: what the scores were made with, else the poses that cover the most of the film."""
    steps = record["steps"]
    scored = [
        step["inputs"].get("poses", "")
        for step in steps.values()
        if step["module"] in ("evaluate.physics", "evaluate.bends")
    ]
    made = [
        f"{name}.{output}"
        for name, step in steps.items()
        for output, its in (step.get("outputs") or {}).items()
        if its["type"] == "poses"
    ]
    for refs in (scored, made):
        found = [path for ref in refs if ref and not is_holdout(path := folder / "artifacts" / ref)]
        if found:
            return max(found, key=lambda path: len(Poses.load(path).t))
    return None


@functools.cache
def _code() -> str:
    digest = hashlib.sha256(mujoco.__version__.encode())
    for file in sorted(file for name in CODE for file in (HERE / name).glob("*.py")):
        digest.update(file.read_bytes())
    return digest.hexdigest()


# --- one try on its shelf --------------------------------------------------------------------------


def name_of(lab: Lab, *decides: Any) -> str:
    return hashlib.sha256(json.dumps([lab.key, *decides], sort_keys=True).encode()).hexdigest()[:16]


def shelve(lab: Lab, folder: Path, case: Case) -> None:
    """What is not the scene's own, kept for the engine and for whoever draws it."""
    case.params.save(folder / "params")
    if case.scene is not lab.case.scene:
        case.scene.save(folder / "scene")
    if case.assets is not lab.case.assets:
        case.assets.save(folder / "assets")


def parts_of(lab: Lab, name: str) -> dict[str, Path]:
    """As `scenes.parts`, for a try."""
    own = {kind: lab.folder / name / kind for kind in ("scene", "params", "assets", "rollout")}
    return {**lab.parts, **{kind: path for kind, path in own.items() if path.exists()}}


def case_of(lab: Lab, name: str) -> Case:
    parts = parts_of(lab, name)
    scene = Scene.load(parts["scene"]) if parts["scene"] != lab.parts["scene"] else lab.case.scene
    assets = Assets.load(parts["assets"]) if parts["assets"] != lab.parts["assets"] else lab.case.assets
    return replace(lab.case, scene=scene, params=Params.load(parts["params"]), assets=assets)


def rollout_of(lab: Lab, name: str) -> Rollout | None:
    return Rollout.load(path) if (path := lab.folder / name / "rollout").exists() else None


# --- small files -----------------------------------------------------------------------------------


def write(path: Path, value: Any) -> None:
    """Whole or not at all, also when two write at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{uuid.uuid4().hex}.part")
    part.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(part, path)


def read(path: Path, missing: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return missing


def paced(lab: Lab) -> float | None:
    """s that a run of this scene takes here, the median of the last ones; None: none has run yet."""
    took = sorted(read(lab.folder / "pace.json", []))
    return took[len(took) // 2] if took else None


def took(lab: Lab, seconds: float) -> None:
    write(lab.folder / "pace.json", [*read(lab.folder / "pace.json", []), round(seconds, 3)][-PACES:])
