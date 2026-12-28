"""The same scene with something changed: a new scene, new numbers, new shapes. What it is made from stays as it is.

    {"numbers": {name: value},                              by the names of `contract.PARAMETERS`
     "things": {id: {pos, quat, mass_kg, scale, speed, gone}},
     "added": [{id, kind: "box" | "ball" | "cylinder", size_m, pos, quat, mass_kg, like}],
     "gravity": m/s^2, "seconds": s}

Places are those at the start of the run, in the world. A thing that is turned or enlarged and not placed keeps its lowest point where
it was, so that it stands on what it stood on. `speed` is for what is driven or let down by a hand: 2 is twice as fast. `size_m` is
that of `contract.Shape`; an added thing touches others as the thing `like` it does, or as the first one that can move.

`plain` gives the same change the same form and leaves out what changes nothing; `changed` makes the case for an engine.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ...contract import Asset, Assets, Params, Quantity, Rollout, Scene, Shape, geom, mesh, placed
from ...contract.artifacts import OBJECT_ID, PARAM_NAME
from ...engines.mujoco import DENSITY, POSSIBLE
from ...evaluate.motion import solids
from ...scene import mjcf, start
from ...sysid import priors
from .words import Say, impossible, named, out_of_range, particle, with_particle

Pose = tuple[np.ndarray, np.ndarray]
OFFSETS = {"dx", "dy", "dyaw", "delay"}  # of one take; `placed` turns them into places and times
LIMITS: dict[str, tuple[float, float, str, Say]] = {
    "mass_kg": (1e-5, 1e3, "kg", {"en": "the weight", "ko": "무게"}),
    "scale": (0.2, 5.0, "", {"en": "the size, as a multiple of what it is,", "ko": "크기의 배율"}),
    "speed": (0.1, 10.0, "", {"en": "the speed, as a multiple of what it is,", "ko": "빠르기의 배율"}),
    "gravity": (0.0, 100.0, "m/s²", {"en": "gravity", "ko": "중력"}),
    "seconds": (0.5, 30.0, "s", {"en": "the length of a run", "ko": "실행 길이"}),
    "size_m": (1e-3, 2.0, "m", {"en": "the size of a new thing", "ko": "새 물건의 크기"}),
}
WORDS: dict[str, Say] = {  # by the end of a parameter's name
    "friction": {"en": "friction", "ko": "마찰"},
    "restitution": {"en": "bounce", "ko": "튀는 정도"},
    "density": {"en": "density", "ko": "밀도"},
    "young": {"en": "stiffness", "ko": "단단함"},
}
LENGTHS = {"box": 3, "ball": 1, "cylinder": 2}  # how many of them say its size
MOST_ADDED = 20
FAR = 10.0  # m; what is further away than this is out of the scene
DEEP = 1e-3  # m; an engine pushes a smaller overlap apart without a jump
STAND = 1 / 240  # s after which a driver stands still where its recorded way ends
TILTED = 1.0  # deg
# What a compiled scene says about its bodies, whoever wrote the file
DESCRIBES = ["geom_type", "geom_size", "geom_pos", "body_pos", "body_mass", "body_inertia", "mesh_vert"]


@dataclass(frozen=True)
class Case:
    """What an engine computes, the shapes that are measured and drawn with it, and what a person calls its things."""

    scene: Scene
    params: Params
    assets: Assets
    names: Mapping[str, Say]


# --- one form for the same change ------------------------------------------------------------------


def plain(raw: Mapping[str, Any], case: Case) -> dict[str, Any]:
    """The change without what changes nothing, every number with six digits. The same change gives the same answer."""
    _only(raw, {"numbers", "things", "added", "gravity", "seconds"})
    numbers, things, added = raw.get("numbers", {}), raw.get("things", {}), raw.get("added", [])
    if not (isinstance(numbers, dict) and isinstance(things, dict) and isinstance(added, list)):
        raise _not_understood("changes")
    now = places(settled(case))
    values = case.params.values
    asked = {name: _parameter(name, value, case) for name, value in numbers.items()}
    made: dict[str, Any] = {
        "numbers": {k: _short(v) for k, v in asked.items() if k not in values or not _same(v, values[k].value)},
        "things": {i: its for i in things if (its := _thing(i, things[i], case, now))},
        "added": _new_things(added, case),
    }
    made = {name: its for name, its in made.items() if its}
    for name, own in (("gravity", geom.GRAVITY), ("seconds", case.scene.duration)):
        if name in raw and not _same(value := _within(name, raw[name]), own):
            made[name] = _short(value)
    return made


def _parameter(name: str, value: Any, case: Case) -> float:
    if not PARAM_NAME.fullmatch(name) or not _names_in(name) <= _known(case.scene):
        raise impossible("no_such_number", f"This scene has no number {name}.", f"이 장면에는 {name} 값이 없습니다.")
    end = name.rpartition(":")[2]
    low, high = POSSIBLE.get(end, (-math.inf, math.inf))
    if not low <= (number := _number(value)) <= high:
        raise out_of_range(WORDS.get(end, {"en": end, "ko": end}), low, high)
    return number


def _names_in(parameter: str) -> set[str]:
    return set(parameter.rpartition(":")[0].rpartition("/")[2].split("__"))


def _known(scene: Scene) -> set[str]:
    """Every name that a parameter of this scene may speak of."""
    ropes, materials = {r.id for r in scene.ropes}, {s.material for s in scene.soft.values()}
    return {*scene.roles, *scene.surfaces.values(), "support", *ropes, *materials}


def _thing(i: str, its: Any, case: Case, now: Mapping[str, Pose]) -> dict[str, Any]:
    scene = case.scene
    en, ko = named(case.names, i).values()
    ropes = {r.id for r in scene.ropes}
    if i not in scene.roles and i not in ropes:
        said = f"이 장면에는 {with_particle(ko, '이', '가')} 없습니다."
        raise impossible("no_such_thing", f"There is no {en} in this scene.", said)
    if not isinstance(its, dict):
        raise _not_understood(i)
    _only(its, {"pos", "quat", "mass_kg", "scale", "speed", "gone"})
    if its.get("gone"):
        return {"gone": True}
    subject = with_particle(ko, "은", "는")
    driven = i in ropes or scene.roles[i] == "driver"
    if "speed" in its and not driven:
        said = f"{subject} 밖에서 움직이는 물건이 아니어서 빠르기를 정할 수 없습니다."
        raise impossible("not_driven", f"Nothing outside the scene moves the {en}: it has no speed to set.", said)
    if "mass_kg" in its and driven:
        said = f"{subject} 밖에서 움직이므로 무게를 바꾸어도 달라지는 것이 없습니다."
        raise impossible("driven", f"The {en} is moved from outside: its weight would change nothing.", said)
    if i in scene.soft and {"scale", "quat"} & set(its):
        said = f"{subject} 부드러운 물건이라 옮길 수만 있고 돌리거나 키울 수는 없습니다."
        raise impossible("soft", f"The {en} is soft: here it can be moved, but not turned or enlarged.", said)
    made: dict[str, Any] = {k: _short(v) for k in ("scale", "speed") if k in its and (v := _within(k, its[k])) != 1}
    if "mass_kg" in its and not _same(mass := _within("mass_kg", its["mass_kg"]), mass_of(case, i)):
        made["mass_kg"] = _short(mass)
    if i in now:
        pos, quat = now[i]
        if "pos" in its and np.abs((place := _place(its["pos"])) - pos).max() > 1e-6:
            made["pos"] = np.round(place, 6).tolist()
        if "quat" in its and geom.quat_angle(turn := _turn(its["quat"]), quat) > 1e-5:
            made["quat"] = np.round(turn, 7).tolist()
    return made


def _new_things(raw: list[Any], case: Case) -> list[dict[str, Any]]:
    if len(raw) > MOST_ADDED:
        said = f"물건은 {MOST_ADDED}개까지 더할 수 있습니다."
        raise impossible("too_many", f"At most {MOST_ADDED} things can be added.", said)
    scene, made = case.scene, []
    taken = {a.id for a in case.assets.items} | _known(scene) | {"world"}
    movable = [i for i, role in scene.roles.items() if role == "dynamic" and i not in scene.soft]
    for its in raw:
        if not isinstance(its, dict) or not {"id", "kind", "size_m", "pos"} <= set(its):
            raise _not_understood("added")
        _only(its, {"id", "kind", "size_m", "pos", "quat", "mass_kg", "like"})
        i, kind, like = str(its["id"]), its["kind"], its.get("like", next(iter(movable), None))
        if kind not in LENGTHS or not OBJECT_ID.fullmatch(i) or like not in movable:
            raise _not_understood("added")
        if i in taken:
            said = f"{i}라는 이름의 물건이 이미 있습니다."
            raise impossible("name_taken", f"There is already a thing with the name {i}.", said)
        taken.add(i)
        size = [_short(_within("size_m", x)) for x in _row(its["size_m"], LENGTHS[kind], "size_m")]
        pos, quat = _place(its["pos"]), _turn(its.get("quat", [1, 0, 0, 0]))
        new = {"id": i, "kind": kind, "size_m": size, "like": like}
        new |= {"pos": np.round(pos, 6).tolist(), "quat": np.round(quat, 7).tolist()}
        if "mass_kg" in its:
            new["mass_kg"] = _short(_within("mass_kg", its["mass_kg"]))
        made.append(new)
    return made


def _only(given: Mapping[str, Any], known: Collection[str]) -> None:
    if unknown := sorted(set(given) - set(known)):
        raise _not_understood(unknown[0])


def _not_understood(what: str) -> Exception:
    said = f"바꿀 내용 가운데 “{what}”{particle(what, '을', '를')} 이해하지 못했습니다."
    return impossible("not_understood", f"The part “{what}” of the change is not understood.", said)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise impossible("not_a_number", "A number is missing.", "숫자가 빠져 있습니다.")
    return float(value)


def _within(name: str, value: Any) -> float:
    low, high, unit, what = LIMITS[name]
    if not low <= (number := _number(value)) <= high:
        raise out_of_range(what, low, high, unit)
    return number


def _place(raw: Any) -> np.ndarray:
    place = np.array(_row(raw, 3, "pos"))
    if np.abs(place).max() > FAR:
        raise impossible("too_far", f"That is more than {FAR:g} m away.", f"{FAR:g} m보다 먼 곳입니다.")
    return place


def _turn(raw: Any) -> np.ndarray:
    turn = np.array(_row(raw, 4, "quat"))
    if (length := np.linalg.norm(turn)) < 1e-6:
        raise _not_understood("quat")
    return turn / length * (1 if turn[0] >= 0 else -1)


def _row(raw: Any, count: int, name: str) -> list[float]:
    if not isinstance(raw, list) or len(raw) != count:
        raise _not_understood(name)
    return [_number(x) for x in raw]


def _short(value: float) -> float:
    return float(f"{value:.6g}")


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6)


def mass_of(case: Case, i: str) -> float:
    """kg"""
    density = case.params.values.get(f"/objects/{i}:density")
    return (density.value if density else DENSITY) * case.assets.get(i).volume


# --- the new case ----------------------------------------------------------------------------------


def changed(case: Case, changes: Mapping[str, Any], folder: Path) -> Case:
    """What `plain` has read, applied. New files go into `folder/scene` and `folder/assets`; a change of numbers alone needs none."""
    case = dataclasses.replace(case, params=_with_numbers(case.params, changes.get("numbers", {})))
    things: Mapping[str, dict[str, Any]] = changes.get("things", {})
    if any(set(its) - {"mass_kg"} for its in things.values()) or set(changes) - {"numbers", "things"}:
        draft = _Draft(case, folder)
        draft.remove({i for i, its in things.items() if "gone" in its})
        for i, its in things.items():
            if "scale" in its:
                draft.enlarge(i, its["scale"])
            if "pos" in its or "quat" in its:
                draft.put(i, its.get("pos"), its.get("quat"))
            if "speed" in its:
                draft.hurry(i, its["speed"])
        for new in changes.get("added", ()):
            draft.add(new)
        case = draft.finish(changes.get("seconds", case.scene.duration), changes.get("gravity"))
    heavier = {i: its["mass_kg"] / case.assets.get(i).volume for i, its in things.items() if "mass_kg" in its}
    densities = {f"/objects/{i}:density": density for i, density in heavier.items()}
    return dataclasses.replace(case, params=_with_numbers(case.params, densities))


def _with_numbers(params: Params, numbers: Mapping[str, float]) -> Params:
    made = dict(params.values)
    for name, value in numbers.items():
        was = params.values.get(name)
        unit, log, engine = (was.unit, was.log, was.engine) if was else ("1", False, None)
        made[name] = Quantity(value, unit, 0.0, value, value, "default", "tried out by hand", log, engine=engine)
    return dataclasses.replace(params, values=made)


def settled(case: Case) -> Case:
    """The same case with everything written down where it really starts: the offsets of its take are in the scene, not in the numbers."""
    values = case.params.values
    scene = placed(case.scene, {name: q.value for name, q in values.items()})
    kept = {name: q for name, q in values.items() if name.rpartition(":")[2] not in OFFSETS}
    return dataclasses.replace(case, scene=scene, params=dataclasses.replace(case.params, values=kept))


def places(case: Case) -> dict[str, Pose]:
    """Where everything of a settled case is at the start: the pose of its asset frame."""
    scene, made = case.scene, {}
    model = mujoco.MjModel.from_xml_path(str(scene.xml))
    for i, role in scene.roles.items():
        if i in scene.soft:
            made[i] = _frame(case.assets.nodes[i], scene.soft0[i])
        elif role == "dynamic":
            made[i] = scene.pos0[i], scene.quat0[i]
        elif role == "driver":
            way = Rollout(scene.driver_t[i], {i: scene.driver_pos[i]}, {i: scene.driver_quat[i]})
            made[i] = way.at(i, scene.t0)
        else:
            made[i] = model.body(i).pos.copy(), model.body(i).quat.copy()
    return made


def _frame(nodes: np.ndarray, there: np.ndarray) -> Pose:
    """The pose that brings a body's own nodes to these places."""
    middle, now = nodes.mean(0), there.mean(0)
    u, _, v = np.linalg.svd((nodes - middle).T @ (there - now))
    turn = (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v).T
    return now - turn @ middle, geom.mat_to_quat(turn)


class _Draft:
    """A case while it is being changed. Each act changes only what the draft holds, and leaves it whole."""

    def __init__(self, case: Case, folder: Path) -> None:
        _check_rebuilt(case, folder)
        case = settled(case)
        self.folder, self.names, self.params = folder, case.names, case.params
        self.scene, self.assets, self.values = case.scene, case.assets, dict(case.params.values)
        self.places = places(case)
        self.meshes = folder / "assets" / "meshes"  # made when the first new shape comes

    def remove(self, gone: set[str]) -> None:
        if not gone:
            return
        gone = gone | {r.id for r in self.scene.ropes if r.body in gone}
        if not any(role == "dynamic" and i not in gone for i, role in self.scene.roles.items()):
            said = "그러면 움직일 수 있는 물건이 하나도 남지 않습니다."
            raise impossible("nothing_left", "Then nothing would be left that can move.", said)
        for name in ("scene", "assets"):  # every table by things loses its rows
            value = getattr(self, name)
            tables = {f.name: t for f in dataclasses.fields(value) if isinstance(t := getattr(value, f.name), dict)}
            left = {field: {i: x for i, x in table.items() if i not in gone} for field, table in tables.items()}
            setattr(self, name, dataclasses.replace(value, **left))
        self.scene = dataclasses.replace(self.scene, ropes=[r for r in self.scene.ropes if r.id not in gone])
        self.assets = dataclasses.replace(self.assets, items=[a for a in self.assets.items if a.id not in gone])
        self.places = {i: pose for i, pose in self.places.items() if i not in gone}
        self.values = {name: q for name, q in self.values.items() if _names_in(name) <= _known(self.scene)}

    def enlarge(self, i: str, factor: float) -> None:
        was, (pos, quat) = self.assets.get(i), self.places[i]
        low = self._low(i, quat)
        shapes = [
            dataclasses.replace(
                s,
                size=[x * factor for x in s.size],
                pos=[x * factor for x in s.pos],
                rounding=s.rounding * factor,
                mesh=s.mesh and self._enlarged(s.mesh, i, factor),
            )
            for s in was.collision
        ]
        self._set_asset(
            dataclasses.replace(
                was,
                collision=shapes,
                visual=self._enlarged(was.visual, i, factor),
                volume=was.volume * factor**3,
                inertia=[x * factor**2 for x in was.inertia],
            )
        )
        if held := next(
            (r for r in self.scene.ropes if r.body == i), None
        ):  # it grows down from where the hand holds it
            self.places[i] = pos + geom.quat_to_mat(quat) @ np.multiply(held.point, 1 - factor), quat
            larger = dataclasses.replace(held, point=[x * factor for x in held.point])
            self._set_ropes({held.id: larger})
        else:
            self.places[i] = pos + [0, 0, low - self._low(i, quat)], quat

    def put(self, i: str, pos: list[float] | None, quat: list[float] | None) -> None:
        """At another place from the start on, with all that goes with it: its way, or the strap that holds it."""
        was, before = self.places[i]
        turn = before if quat is None else np.asarray(quat)
        if pos is not None:
            place = np.asarray(pos)
        elif self.scene.roles[i] == "driver":
            place = was
        else:
            place = was + [0, 0, self._low(i, before) - self._low(i, turn)]
        step = geom.quat_mul(turn, geom.quat_conj(before))

        def along(points: Any) -> np.ndarray:
            return (np.asarray(points, float) - was) @ geom.quat_to_mat(step).T + place

        self.places[i] = place, turn
        scene = self.scene
        if i in scene.soft:
            self._check_level(i, place[2] - was[2])
            tables = {name: getattr(scene, name) for name in ("soft0", "cover0")}
            moved = {name: table | {i: along(table[i])} for name, table in tables.items() if i in table}
            self.scene = dataclasses.replace(scene, **moved)
        elif i in scene.driver_t:
            way, turns = along(scene.driver_pos[i]), geom.quat_mul(step, scene.driver_quat[i])
            tables = {"driver_pos": scene.driver_pos | {i: way}, "driver_quat": scene.driver_quat | {i: turns}}
            self.scene = dataclasses.replace(scene, **tables)
        if held := [r for r in scene.ropes if r.body == i]:
            self._check_upright(i, step)
            path = {r.id: [[t, *along(x)] for t, *x in r.path] for r in held}
            self._set_ropes({r.id: dataclasses.replace(r, top=along(r.top).tolist(), path=path[r.id]) for r in held})

    def hurry(self, i: str, factor: float) -> None:
        scene = self.scene
        if i in scene.driver_t:
            clock = scene.driver_t | {i: scene.t0 + (scene.driver_t[i] - scene.t0) / factor}
            self.scene = dataclasses.replace(scene, driver_t=clock)
        else:
            rope = next(r for r in scene.ropes if r.id == i)
            faster = dataclasses.replace(rope, speed=rope.speed * factor, drift=[x * factor for x in rope.drift])
            self._set_ropes({i: faster})

    def add(self, new: Mapping[str, Any]) -> None:
        i, kind, size = new["id"], new["kind"], new["size_m"]
        sharpest = min(1e-3, 0.05 * min(size))  # m; no edge is quite sharp, and an engine needs it round
        shape, body, symmetry = {
            "box": lambda: (Shape("box", size, rounding=sharpest), mesh.box(size, sharpest), "box"),
            "ball": lambda: (Shape("sphere", size), mesh.sphere(*size), "sphere"),
            "cylinder": lambda: (Shape("cylinder", size), mesh.cylinder(*size), "axis_z"),
        }[kind]()
        volume, _, inertia = mesh.solid(body)
        moments, axes = mesh.principal(inertia)
        mesh.write_obj(self._new_mesh(f"{i}.obj"), body)
        surface = self.scene.surfaces[new["like"]]
        asset = Asset(
            i, "dynamic", [shape], f"{i}.obj", volume, moments.tolist(), axes.tolist(), symmetry, surface,
            method="added by hand",
        )  # fmt: skip
        self.assets = dataclasses.replace(self.assets, items=[*self.assets.items, asset])
        self.places[i] = np.asarray(new["pos"]), np.asarray(new["quat"])
        rows = {"roles": "dynamic", "surfaces": surface, "linvel0": np.zeros(3), "angvel0": np.zeros(3)}
        self.scene = dataclasses.replace(self.scene, **{k: getattr(self.scene, k) | {i: x} for k, x in rows.items()})
        density = new["mass_kg"] / volume if "mass_kg" in new else self._density(new["like"])
        self.values = _with_numbers(Params(self.values), {f"/objects/{i}:density": density}).values
        for other in {*self.scene.surfaces.values(), "support"}:  # two things of one surface may never have met before
            pair = f"/pairs/{'__'.join(sorted((surface, other)))}:friction"
            self.values.setdefault(pair, priors.guess("unknown", "unknown")[0])

    def finish(self, seconds: float, gravity: float | None) -> Case:
        scene, moving = self.scene, [i for i, role in self.scene.roles.items() if role == "dynamic"]
        rigid = [i for i in moving if i not in scene.soft]
        ways = {i: _until(scene.t0 + seconds, scene, i) for i in scene.driver_t}
        xml = mjcf.write(self.folder / "scene" / "mjcf", self.assets, self.places)
        if gravity is not None:
            head, rest = xml.read_text().split("\n", 1)
            xml.write_text(f'{head}\n  <option gravity="0 0 {-gravity:.9g}"/>\n{rest}')
        scene = dataclasses.replace(
            scene,
            mjcf=xml.parent,
            duration=seconds,
            pos0={i: self.places[i][0] for i in rigid},
            quat0={i: self.places[i][1] for i in rigid},
            **{f"driver_{name}": {i: way[k] for i, way in ways.items()} for k, name in enumerate(("t", "pos", "quat"))},
        )
        made = Case(scene, dataclasses.replace(self.params, values=self.values), self.assets, self.names)
        _check_apart(made)
        return made

    def _density(self, i: str) -> float:
        known = self.values.get(f"/objects/{i}:density")
        return known.value if known else DENSITY

    def _low(self, i: str, quat: np.ndarray) -> float:
        """m, how far the lowest point of a thing is above its origin."""
        points, radius = start.corners(self.assets.get(i), self.assets.meshes)
        return float((points @ geom.quat_to_mat(quat)[2] - radius).min())

    def _set_asset(self, asset: Asset) -> None:
        items = [asset if a.id == asset.id else a for a in self.assets.items]
        self.assets = dataclasses.replace(self.assets, items=items)

    def _set_ropes(self, new: Mapping[str, Any]) -> None:
        self.scene = dataclasses.replace(self.scene, ropes=[new.get(r.id, r) for r in self.scene.ropes])

    def _enlarged(self, name: str, i: str, factor: float) -> str:
        """The name of a new mesh: that of `name`, larger."""
        lines = (Path(self.assets.meshes) / name).read_text().splitlines()
        target = self._new_mesh(f"{i}-larger-{name}")
        target.write_text("\n".join(_farther(line, factor) for line in lines) + "\n")
        return target.name

    def _new_mesh(self, name: str) -> Path:
        """Where a new mesh goes: a folder in which the old ones are links."""
        if not self.meshes.exists():
            self.meshes.mkdir(parents=True)
            for old in Path(self.assets.meshes).resolve().iterdir():
                (self.meshes / old.name).symlink_to(old)
            self.assets = dataclasses.replace(self.assets, meshes=self.meshes)
        return self.meshes / name

    def _check_level(self, i: str, up: float) -> None:
        if abs(up) > DEEP:
            en, ko = named(self.names, i).values()
            said = (
                f"{with_particle(ko, '은', '는')} 부드러운 물건이라 바닥을 따라 옮길 수만 있고 들어 올릴 수는 없습니다."
            )
            raise impossible("soft", f"The {en} is soft: it can be moved along the table, but not lifted.", said)

    def _check_upright(self, i: str, step: np.ndarray) -> None:
        if np.degrees(np.arccos(np.clip(geom.quat_to_mat(step)[2, 2], -1, 1))) > TILTED:
            en, ko = named(self.names, i).values()
            said = f"{with_particle(ko, '은', '는')} 끈에 매달려 있어 옮기고 돌릴 수는 있지만 기울일 수는 없습니다."
            raise impossible("hangs", f"The {en} hangs on a strap: it can be moved and turned, but not tilted.", said)


def _farther(line: str, factor: float) -> str:
    """A line of an OBJ file with its place that many times as far from the origin."""
    if not line.startswith("v "):
        return line
    x, y, z, *rest = line.split()[1:]
    return " ".join(["v", *(f"{float(c) * factor:.9g}" for c in (x, y, z)), *rest])


def _until(end: float, scene: Scene, i: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The way of a driver, times, places and turns, that lasts until `end`: where it is known no longer, it stands still."""
    t, pos, quat = scene.driver_t[i], scene.driver_pos[i], scene.driver_quat[i]
    if t[-1] >= end + STAND:
        return t, pos, quat
    return np.append(t, [t[-1] + STAND, end + 2 * STAND]), *(np.concatenate([x, x[-1:], x[-1:]]) for x in (pos, quat))


# --- whether it can be ------------------------------------------------------------------------------


def _check_rebuilt(case: Case, folder: Path) -> None:
    """Refuses a scene whose file does not follow from its shapes: written again with a change it would be another scene."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as here:
        files = mjcf.write(Path(here), case.assets, places(case)), case.scene.xml
        one, two = (mujoco.MjModel.from_xml_path(str(file)) for file in files)
    pairs = [(getattr(one, name), getattr(two, name)) for name in DESCRIBES]
    pairs.append(
        (one.geom_user.sum(1), two.geom_user.sum(1))
    )  # how round the edges are; without boxes there is no such column
    if not all(a.shape == b.shape and np.allclose(a, b, rtol=1e-5, atol=1e-7) for a, b in pairs):
        raise impossible(
            "old_scene",
            "An older version put this scene together: its numbers can be changed, its things cannot. Make the scene again to move them.",
            "예전 버전으로 만든 장면이라 숫자는 바꿀 수 있지만 물건은 바꿀 수 없습니다. 장면을 다시 만들면 옮길 수 있습니다.",
        )


def _check_apart(case: Case) -> None:
    """Refuses a start at which two things are deeper in each other than an engine takes without a jump."""
    deep = max([*_rigid_overlaps(case.scene), *_soft_overlaps(case)], default=(0.0, "", ""))
    depth, a, b = deep
    if depth <= DEEP:
        return
    mm = f"{1e3 * depth:.0f} mm"
    if "support" in (a, b):
        en, ko = named(case.names, a if b == "support" else b).values()
        said = f"{with_particle(ko, '이', '가')} 탁자 속에 {mm} 들어가 있습니다. 조금 올리세요."
        raise impossible("inside_the_table", f"The {en} is {mm} inside the table. Lift it a little.", said)
    one, other = named(case.names, a), named(case.names, b)
    en = f"The {one['en']} and the {other['en']} are inside each other, {mm} deep. Move them apart."
    ko = f"{with_particle(one['ko'], '과', '와')} {with_particle(other['ko'], '이', '가')} {mm} 겹쳐 있습니다. 조금 떼어 놓으세요."
    raise impossible("inside_each_other", en, ko)


def _rigid_overlaps(scene: Scene) -> list[tuple[float, str, str]]:
    model = mujoco.MjModel.from_xml_path(str(scene.xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = [model.body(b).name for b in model.geom_bodyid]
    names = ["support" if name == "world" else name for name in names]
    found = []
    for g, h in itertools.combinations(range(model.ngeom), 2):
        if names[g] != names[h] and "dynamic" in (scene.roles.get(names[g]), scene.roles.get(names[h])):
            found.append((-mujoco.mj_geomDistance(model, data, g, h, 0.0, None), names[g], names[h]))
    return found


def _soft_overlaps(case: Case) -> list[tuple[float, str, str]]:
    """How deep the nodes of soft things are in rigid ones."""
    from scipy.spatial import ConvexHull

    scene, found = case.scene, []
    now = places(case) if scene.soft else {}
    for i in (i for i in scene.roles if scene.soft and i not in scene.soft):
        pos, quat = now[i]
        for points in solids(case.assets, case.assets.get(i)):
            sides = ConvexHull(points @ geom.quat_to_mat(quat).T + pos).equations
            for thing, nodes in scene.soft0.items():
                within = -(nodes @ sides[:, :3].T + sides[:, 3]).max(1)
                found.append((float(within.max()), i, thing))
    return found
