"""What the page says about a scene: its things, the numbers that somebody can vary, the moments that matter, and at most five facts.

Moments and facts come from the detectors with which `tries` reads the film and every run, so that no two places contradict each other."""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Asset, Assets, Camera, Clip, Frames, Masks, Params, Poses, Rollout, Scene, mesh
from ..core import clips
from . import media, names
from .tries.changes import Case
from .tries.knobs import knobs
from .tries.measures import IN_FILM_AND_RUN, MM, Ruler

Record = dict[str, Any]
Parts = Mapping[str, Path]
MOST = 5  # facts
BY_THE_ENGINE = {"en": "the physics engine", "ko": "물리 엔진"}
BY_THE_RENDERER = {"en": "counted when the pictures were drawn", "ko": "화면을 그릴 때 셈"}
WAY = {"en": "Average distance from the real ones while they move", "ko": "움직이는 동안 실제와의 평균 거리"}
REST = {"en": "Average distance from the real ones at the end", "ko": "멈춘 자리에서 실제와의 평균 거리"}
OVERLAP = {"en": "The deepest that two things go into each other", "ko": "두 물건이 가장 깊이 겹친 정도"}
PLATE = {
    "en": "Part of the picture that is the film itself, the empty room",
    "ko": "화면에서 영상의 빈 방을 그대로 쓴 부분",
}


def scene(folder: Path, beside: Path, its: Parts) -> Record:
    """`beside`: the report of the step that laid both films beside each other."""
    case, frames = _case(its), Frames.load(its["frames"])
    address = f"/api/scenes/{folder.name}"
    return {
        "film": {
            "both": f"{address}/both.mp4",
            "real": f"{address}/real.mp4",
            "simulated": f"{address}/simulated.mp4",
            "fps": float(media.rate(frames)),
            "frames": len(frames.t),
            "size": list(frames.size),
            "t0": float(frames.t[0]),
        },
        "moments": moments(its),
        "facts": _facts(its, case, frames),
        "things": [_thing(case, i) for i in case.scene.roles],
        "numbers": knobs(case),
        "credit": _credit(beside, its),
    }


def moments(its: Parts) -> list[Record]:
    """When something happens in the simulation that one would point at, in the time of the film."""
    happens = {fact["id"]: fact for fact in _happens(its) if fact["unit"] == "s" and fact["value"] is not None}
    if "touches" in happens:
        happens.pop("moves", None)  # that is what the touch does
    if "first_falls" in happens and happens["first_falls"]["value"] == happens["last_falls"]["value"]:
        del happens["last_falls"]
    made = [{"id": name, "t": round(fact["value"], 3), "say": fact["say"]} for name, fact in happens.items()]
    return sorted(made, key=lambda moment: moment["t"])


def _facts(its: Parts, case: Case, frames: Frames) -> list[Record]:
    """The first five that are known, those that say most about how near the simulation is first."""
    run = Rollout.load(its["rollout"])
    happens = {fact["id"]: fact for fact in _happens(its)}
    far = _ruler(its, case).from_film(run, case) or {"way": None, "rest": None}
    made = [
        happens.get("fall"),
        _fact("way", WAY, far["way"] and far["way"] / MM, "m", IN_FILM_AND_RUN),
        _fact("rest", REST, far["rest"] and far["rest"] / MM, "m", IN_FILM_AND_RUN),
        happens.get("height")
        and happens["height"]
        | {k: happens["height"][k] and happens["height"][k] / MM for k in ("value", "real")}
        | {"unit": "m"},
        happens.get("rests"),
        _fact("overlap", OVERLAP, float(run.overlap.max()), "m", BY_THE_ENGINE),
        _fact("plate", PLATE, 100 * frames.plate_share or None, "%", BY_THE_RENDERER),
    ]
    keys = ("id", "say", "value", "real", "unit", "measured_by")
    return [{key: fact[key] for key in keys} for fact in made if fact and fact["value"] is not None][:MOST]


def _fact(name: str, say: names.Say, value: float | None, unit: str, by: names.Say) -> Record:
    return {"id": name, "say": say, "value": value, "real": None, "unit": unit, "measured_by": by}


def _happens(its: Parts) -> list[Record]:
    case, run = _case(its), Rollout.load(its["rollout"])
    return _ruler(its, case).facts(run, case, run)


def _case(its: Parts) -> Case:
    scene, params, assets = (kind.load(its[kind.TYPE]) for kind in (Scene, Params, Assets))
    said = {info.id: info.label for info in Masks.load(its["masks"]).objects} if "masks" in its else {}
    return Case(scene, params, assets, {i: names.thing(said.get(i, i), scene.surfaces[i]) for i in scene.roles})


def _ruler(its: Parts, case: Case) -> Ruler:
    return Ruler(case, Camera.load(its["camera"]), Poses.load(its["track"]) if "track" in its else None)


def _thing(case: Case, i: str) -> Record:
    asset, role = case.assets.get(i), case.scene.roles[i]
    density = case.params.values.get(f"/objects/{i}:density")
    return {
        "id": i,
        "label": case.names[i],
        "role": role,
        "kind": "soft" if asset.soft else asset.collision[0].kind if len(asset.collision) == 1 else "compound",
        "size_m": _size(case.assets, asset),
        "mass_kg": density.value * asset.volume if density and role == "dynamic" else None,
        "surface": case.scene.surfaces[i],
    }


def _size(assets: Assets, asset: Asset) -> list[float]:
    """Along x, y and z of its own frame."""
    corners = assets.nodes[asset.id] if asset.soft else mesh.read_obj(assets.visual_path(asset.id)).vertices
    return np.ptp(corners, axis=0).tolist()


def _credit(beside: Path, its: Parts) -> str | None:
    """Whose film it is: what the recipe says, else what the project's own clips say about this very file."""
    if said := json.loads((beside.resolve().parent / "step.json").read_text())["params"].get("credit"):
        return said
    return _known_films().get(Clip.load(its["clip"]).source.get("sha256"))


@functools.cache
def _known_films() -> dict[str, str]:
    found = {}
    for clip in clips.known():
        said = clips.about(clip)
        by = {
            source["id"]: f"{source['name']}, {source['licence']['name'].split(' (')[0]}" for source in said["sources"]
        }
        found |= {file["sha256"]: by[file["source"]] for file in said["files"]}
    return found
