"""What the page says about a scene: its things, the numbers that somebody can vary, the moments that matter, and at most five facts.

Moments and facts come from the detectors with which `tries` reads the film and every run, so that no two places contradict each other."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Asset, Assets, Camera, Clip, Frames, Masks, Params, Poses, Rollout, Scene, mesh
from ..core import clips
from . import media, names, notes
from .tries.changes import Case
from .tries.happens import BY_THE_ENGINE, IN_FILM_AND_RUN
from .tries.knobs import knobs
from .tries.measures import Ruler

Record = dict[str, Any]
Parts = Mapping[str, Path]
MOST = 5  # facts
GUESSED = 0.08  # `Camera.scale_sigma` from which on nobody has measured anything: `drafts` hands a guess on with 0.1, a measured size with 0.05 at most
AT_ONCE = 3  # pictures
BY_THE_RENDERER = {"en": "Counted when the pictures were drawn.", "ko": "화면을 그릴 때 셌습니다."}
WAY = {"en": "Average distance from the video while things move", "ko": "움직이는 동안 영상과의 평균 거리"}
REST = {
    "en": "Average distance from the video at the end, for things still in the picture",
    "ko": "멈춘 자리에서 영상과의 평균 거리, 화면에 남은 것만",
}
ACROSS = {  # one camera hardly shows how far away a thing is, so `evaluate` leaves that direction out
    "en": "Measured in the same way in the video and in the simulation, sideways and up or down; how far away a thing is "
    "does not count.",
    "ko": "영상과 시뮬레이션을 같은 방법으로 쟀습니다. 옆과 위아래만 재고, 카메라에서 얼마나 먼지는 넣지 않았습니다.",
}
OVERLAP = {
    "en": "How deep things sink into each other at most (0 is perfect)",
    "ko": "물건끼리 파고든 깊이, 가장 클 때 (0이면 완벽)",
}
PLATE = {
    "en": "Part of the picture that is the video itself, the empty room",
    "ko": "화면에서 영상의 빈 방을 그대로 쓴 부분",
}


def scene(scene_id: str, beside: Path, its: Parts) -> Record:
    """`beside`: the report of the step that laid both films beside each other."""
    case, frames, run = _case(its), Frames.load(its["frames"]), Rollout.load(its["rollout"])
    camera = Camera.load(its["camera"])
    ruler = Ruler(case, camera, Poses.load(its["track"]) if "track" in its else None)
    happens = {fact["id"]: fact for fact in ruler.facts(run, case, run)}
    address = f"api/scenes/{scene_id}"
    things = [_thing(case, i) for i in case.scene.roles]
    return {
        "guessed": camera.scale_sigma >= GUESSED,
        "film": {
            "both": f"{address}/both.mp4",
            "first": f"{address}/both.jpg",
            "real": f"{address}/real.mp4",
            "simulated": f"{address}/simulated.mp4",
            "fps": float(media.rate(frames.t)),  # of the recording, the clock of every time that is said here
            "plays": float(media.plays(frames.t)),  # of the files
            "frames": len(frames.t),
            "size": list(frames.size),
            "t0": float(frames.t[0]),
            "middle": _middle(run, case, camera, frames.size),
        },
        "moments": _moments(happens, float(run.t[0]) + AT_ONCE / float(media.rate(frames.t))),
        "facts": _facts(happens, ruler.from_film(run, case) or {}, run, frames, _yardstick(things)),
        "drift": None,  # m, how far a newer run that the facts are of ends from the one in the film
        "things": things,
        "numbers": knobs(case),
        "credit": _credit(beside, its),
    }


def _middle(run: Rollout, case: Case, camera: Camera, size: tuple[int, int]) -> float:
    """Where in the picture things move, from 0 at its left edge to 1 at its right one: there a line between video and simulation shows
    something on both sides."""
    ways = [run.pos[i] for i, role in case.scene.roles.items() if role == "dynamic" and i in run.pos]
    if not ways:
        return 0.5
    places = np.concatenate([way[1:] for way in ways])
    moved = np.concatenate([np.linalg.norm(np.diff(way, axis=0), axis=1) for way in ways])
    share = camera.project(places)[0] / size
    moved = moved * ((share >= 0) & (share <= 1)).all(1)  # what has left the picture shows nothing
    return float(np.clip(np.average(share[:, 0], weights=moved), 0.15, 0.85)) if moved.sum() > 1e-3 else 0.5


def _moments(happens: Mapping[str, Record], begun: float) -> list[Record]:
    """When something happens that one would point at, in the time of the film: in the video, whose time the page says beside it, and in the
    simulation where nobody can see it in a video. What moves before `begun` moves from the start."""
    times = {name: fact for name, fact in happens.items() if fact["unit"] == "s" and fact["value"] is not None}
    if "touches" in times or times.get("moves", {"value": begun})["value"] < begun:
        times.pop("moves", None)  # that is what the touch does, or everything moves from the start
    if "last_falls" in times and times["first_falls"]["value"] == times["last_falls"]["value"]:
        del times["last_falls"]
    when = {name: fact["value"] if fact["real"] is None else fact["real"] for name, fact in times.items()}
    made = [{"id": name, "t": round(when[name], 5), "say": fact["say"]} for name, fact in times.items()]
    return sorted(made, key=lambda moment: moment["t"])


def _yardstick(things: list[Record]) -> Record | None:
    """The thinnest side of what moves, to judge a distance by: nobody knows whether 2 mm is much, but a block is in the picture."""
    moving = sorted((thing for thing in things if thing["role"] == "dynamic"), key=lambda thing: min(thing["size_m"]))
    if not moving:
        return None
    thin, sides = moving[0], [min(thing["size_m"]) for thing in moving]
    kinds = {thing["surface"] for thing in moving}
    one_of_many = len(moving) > 1 and len(kinds) == 1 and names.is_thing(*kinds) and sides[-1] < 1.2 * sides[0]
    en, ko = (names.surface(thin["surface"]) if one_of_many else thin["label"]).values()
    article = ("an" if en[0] in "aeiou" else "a") if one_of_many else "the"
    side = ("width", "지름") if thin["kind"] == "sphere" else ("thickness", "두께")
    return {"say": {"en": f"{article} {en}'s {side[0]}", "ko": f"{ko} {side[1]}"}, "value": sides[0]}


def _facts(
    happens: Mapping[str, Record], far: Mapping[str, Any], run: Rollout, frames: Frames, yardstick: Record | None
) -> list[Record]:
    """The first five that are known, those that say most about how near the simulation is first."""
    made = [
        happens.get("fall"),
        _fact("way", WAY, far.get("way"), "m", ACROSS),
        _fact("rest", REST, far.get("rest"), "m", ACROSS),
        happens.get("height"),
        *(fact for name, fact in happens.items() if name.startswith(("bounces:", "travels:"))),
        happens.get("on_top"),
        happens.get("rests"),
        _fact("overlap", OVERLAP, float(run.overlap.max()), "m", BY_THE_ENGINE),
        _fact("plate", PLATE, 100 * frames.plate_share or None, "%", BY_THE_RENDERER),
    ]
    keys = ("id", "say", "value", "real", "unit", "measured_by")
    known = [
        {key: fact[key] for key in keys}
        | {"yardstick": yardstick if fact["id"] in ("way", "rest", "overlap") else None}
        for fact in made
        if fact and fact["value"] is not None
    ][:MOST]
    if far:
        return known
    return [  # nobody followed the video, so the detector has only seen the run
        fact | {"measured_by": BY_THE_ENGINE} if fact["measured_by"] == IN_FILM_AND_RUN else fact for fact in known
    ]


def of_today(facts: list[Record], today: Mapping[str, Any]) -> list[Record]:
    """The same facts, of the scene as the engine of today computes it. Try out compares every try with that run, and two views that are asked the
    same question give one answer."""
    now = {fact["id"]: fact["value"] for fact in today["facts"]}
    now |= {name: (today["far"] or {}).get(name) for name in ("way", "rest")}
    return [fact if now.get(fact["id"]) is None else fact | {"value": now[fact["id"]]} for fact in facts]


def _fact(name: str, say: names.Say, value: float | None, unit: str, by: names.Say) -> Record:
    return {"id": name, "say": say, "value": value, "real": None, "unit": unit, "measured_by": by}


def _case(its: Parts) -> Case:
    scene, params, assets = (kind.load(its[kind.TYPE]) for kind in (Scene, Params, Assets))
    said = {info.id: info.label for info in Masks.load(its["masks"]).objects} if "masks" in its else {}
    return Case(scene, params, assets, {i: names.thing(said.get(i, i), scene.surfaces[i]) for i in scene.roles})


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
    # A run that was copied from another computer has no notes beside its artifacts
    made = notes.read(beside.resolve().parent / "step.json", {"params": {}})
    if said := made["params"].get("credit"):
        return said
    return _known_films().get(Clip.load(its["clip"]).source.get("sha256", ""))


@functools.cache
def _known_films() -> dict[str, str]:
    found = {}
    for clip in clips.known():
        said = clips.about(clip)
        by = {
            source["id"]: f"{source['name']}, {source['licence']['name'].split(' (')[0]}" for source in said["sources"]
        }
        fetched = [file for file in said["files"] if file["sha256"]]  # the others have no hash yet
        found |= {file["sha256"]: by[file["source"]] for file in fetched}
    return found
