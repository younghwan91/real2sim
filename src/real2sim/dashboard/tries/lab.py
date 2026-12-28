"""A scene as those who try things out on it need it, and where they keep what they found.

    <cache>/dashboard/tries/<scene>/<try>/asked.json       {"changes"}, as `changes.plain` gives them
                                         /scene /params /assets   what the engine was given; what is missing here is the scene's own
                                         /rollout          what it computed
                                         /done.json        {"state": "done" | "failed", "seconds", "why", "facts", "against"}; the scene
                                                           as it was also has "drift", its way from the run that the film was drawn from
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
import re
import shutil
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ...contract import Assets, Camera, Params, Poses, Rollout, Scene
from ...core.store import content_key
from .. import export, kept, names, scenes
from .changes import Case, standing_apart
from .knobs import met_in
from .measures import Ruler

HERE = Path(__file__).resolve().parents[2]
CODE = ("contract", "engines/mujoco", "evaluate", "scene", "dashboard/tries")  # what decides a result besides the scene
ENGINES_HERE = ("mujoco",)  # those that compute on any computer
PACES = 8  # so many runs back the pace is remembered
NAME = re.compile(r"[0-9a-f]{16}")  # of a try or a range
LASTS_S = 30 * 86400


@dataclass(frozen=True)
class Lab:
    runs: Path
    id: str
    parts: Mapping[str, Path]  # artifact type -> directory, of the scene
    case: Case
    ruler: Ruler
    engine: str  # name@version, that of the run that is shown
    seconds: float  # that it took
    terms: tuple[str, ...]  # that bind the scene and whatever is made from it
    credit: str | None  # whose film it is
    key: str  # of everything but the change

    @property
    def folder(self) -> Path:
        return kept("tries", self.id)

    @property
    def engine_name(self) -> str:
        return self.engine.partition("@")[0]

    @property
    def here(self) -> bool:
        """Whether the scene's own engine computes on this computer."""
        return self.engine_name in ENGINES_HERE


def lab(runs: Path, scene: str) -> Lab:
    """The scene of a finished run. Asked for again it is there at once, unless the run has changed."""
    scenes.parts(runs, scene)  # refuses what is no scene
    return _lab(runs, scene, (runs / scene / "run.json").stat().st_mtime_ns)


@functools.lru_cache(maxsize=8)
def _lab(runs: Path, scene: str, _: int) -> Lab:
    parts, said = scenes.parts(runs, scene), scenes.described(runs, scene)
    steps = json.loads((runs / scene / "run.json").read_text())["steps"]
    computed = _computed(steps, parts["rollout"].name)
    parts["rollout"] = parts["rollout"].with_name(computed)
    camera = Camera.load(parts["camera"])
    room = {its["id"]: np.array(its["solid"]) for its in export.room(parts, camera) if its["solid"]}
    made = [kind.load(parts[kind.TYPE]) for kind in (Scene, Params, Assets)]
    called = {thing["id"]: thing["label"] for thing in said["things"]} | {i: names.thing(i) for i in room}
    engine = json.loads((parts["rollout"] / "rollout.json").read_text())["engine"]
    if engine.partition("@")[0] not in ENGINES_HERE:
        room = {}  # what is computed elsewhere gets the scene as it is
    met = met_in(Rollout.load(parts["rollout"]), made[0])
    case = standing_apart(Case(*made, called, room, met))
    ruler = Ruler(case, camera, Poses.load(track) if (track := parts.get("track")) else None)
    made_of = [content_key(parts[name].resolve()) for name in ("scene", "params", "assets")]
    key = hashlib.sha256(json.dumps([made_of, track and content_key(track.resolve()), _code()]).encode()).hexdigest()
    seconds = float(steps.get(computed.partition(".")[0], {}).get("seconds") or 0)
    return Lab(runs, scene, parts, case, ruler, engine, seconds, tuple(said["terms"]), said["credit"], key)


def _computed(steps: Mapping[str, Any], shown: str) -> str:
    """The run that the engine computed. What the film was drawn from can be a later one, in which folds were laid over the finished motion."""
    while before := steps.get(shown.partition(".")[0], {"inputs": {}})["inputs"].get("rollout"):
        shown = before
    return shown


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


def forget() -> None:
    """Throws away what nobody has kept and nobody has asked for in a while: each run is about a megabyte."""
    for shelf in kept("tries").glob("*/"):
        stays = set(read(shelf / "names.json", {}))
        for sweep in filter(None, (read(shelf / f"{name}.json") for name in tuple(stays))):
            stays |= {one["id"] for one in [sweep["own"], *sweep["tries"]]}
        for path in shelf.iterdir():
            if NAME.fullmatch(path.stem) and path.stem not in stays and path.stat().st_mtime < time.time() - LASTS_S:
                shutil.rmtree(path) if path.is_dir() else path.unlink()


# --- small files -----------------------------------------------------------------------------------


def write(path: Path, value: Any) -> None:
    """Whole or not at all, also when two write at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{uuid.uuid4().hex}.part")
    part.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(part, path)


def read(path: Path, missing: Any = None) -> Any:
    """What `write` wrote. A number that is none is None: the page's JSON knows no NaN."""
    try:
        return json.loads(path.read_text(), parse_constant=lambda _: None)
    except FileNotFoundError:
        return missing


def paced(lab: Lab) -> float | None:
    """s that a run of this scene takes here, the median of the last ones; None: none has run yet."""
    took = sorted(read(lab.folder / "pace.json", []))
    return took[len(took) // 2] if took else None


def took(lab: Lab, seconds: float) -> None:
    write(lab.folder / "pace.json", [*read(lab.folder / "pace.json", []), round(seconds, 3)][-PACES:])
