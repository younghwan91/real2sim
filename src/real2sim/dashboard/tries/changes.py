"""The same scene with something changed: a new scene, new numbers, new shapes. What it is made from stays as it is.

What a person asked for comes from `asked.plain`, where the format stands. `changed` makes the case that is kept and drawn, `with_room`
from it the one that the engine gets: there what stands around in the film holds things, too.
"""

from __future__ import annotations

import dataclasses
import itertools
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ...contract import Asset, Assets, Params, Quantity, Rollout, Scene, Shape, geom, mesh, placed
from ...engines.mujoco import DENSITY
from ...evaluate.motion import solids
from ...scene import mjcf, start
from ...sysid import priors
from .. import Trouble
from .words import Say, impossible, named, with_particle

Pose = tuple[np.ndarray, np.ndarray]
OFFSETS = {"dx", "dy", "dyaw", "delay"}  # of one take; `placed` turns them into places and times
DEEP = 1e-3  # m; an engine pushes a smaller overlap apart without a jump
ROLLS = {"ball", "cylinder"}  # what is round
STAND = 1 / 240  # s after which a driver stands still where its recorded way ends
TILTED = 1.0  # deg
SHORTEST = 0.5  # s, of a run
DESCRIBES = ["geom_type", "geom_size", "geom_pos", "body_pos", "body_mass", "body_inertia"]  # of a compiled scene


@dataclass(frozen=True, eq=False)
class Case:
    """What an engine computes, the shapes that are measured and drawn with it, and what a person calls its things."""

    scene: Scene
    params: Params
    assets: Assets
    names: Mapping[str, Say]
    # What only stands around in the film, by its id: the corners (N, 3) of its hull, m, world
    room: Mapping[str, np.ndarray] = field(default_factory=dict)
    met: Collection[frozenset[str]] | None = (
        None  # the surfaces that touch in the run of the scene as it was; None: nobody looked
    )


def names_in(parameter: str) -> set[str]:
    return set(parameter.rpartition(":")[0].rpartition("/")[2].split("__"))


def known_names(scene: Scene) -> set[str]:
    """Every name that a parameter of this scene may speak of."""
    ropes, materials = {r.id for r in scene.ropes}, {s.material for s in scene.soft.values()}
    return {*scene.roles, *scene.surfaces.values(), "support", *ropes, *materials}


def mass_of(case: Case, i: str) -> float:
    """kg"""
    density = case.params.values.get(f"/objects/{i}:density")
    return (density.value if density else DENSITY) * case.assets.get(i).volume


# --- the new case ----------------------------------------------------------------------------------


def changed(case: Case, changes: Mapping[str, Any], folder: Path) -> Case:
    """What `asked.plain` has read, applied. New files go into `folder/scene` and `folder/assets`; numbers alone need none."""
    case = dataclasses.replace(case, params=_with_numbers(case.params, changes.get("numbers", {})))
    things: Mapping[str, dict[str, Any]] = changes.get("things", {})
    if any(set(its) - {"mass_kg"} for its in things.values()) or set(changes) - {"numbers", "things"}:
        draft = _Draft(case, folder, changes.get("at"))
        draft.remove({i for i, its in things.items() if "gone" in its})
        for i, its in things.items():
            if "scale" in its:
                draft.enlarge(i, its["scale"])
            if "pos" in its or "quat" in its:
                draft.put(i, its.get("pos"), its.get("quat"))
            if "speed" in its:
                draft.hurry(i, its["speed"])
            draft.throw(i, its)
        for new in changes.get("added", ()):
            draft.add(new)
        case = draft.finish(changes.get("seconds"), changes.get("gravity"))
        with tempfile.TemporaryDirectory(dir=folder) as here:  # nothing may be inside of what stands around, either
            with_room(case, Path(here))
    heavier = {i: its["mass_kg"] / case.assets.get(i).volume for i, its in things.items() if "mass_kg" in its}
    densities = {f"/objects/{i}:density": density for i, density in heavier.items()}
    return dataclasses.replace(case, params=_with_numbers(case.params, densities))


def with_room(case: Case, folder: Path) -> Case:
    """The case as an engine gets it. What stands around in the film is fixed there and touches like the table, so that it needs no numbers."""
    if not case.room:
        return case
    draft = _Draft(case, folder)
    for i, corners in case.room.items():
        draft.stand(i, corners)
    return draft.finish()


def standing_apart(case: Case) -> Case:
    """The case without what its things are in from the start: there the hull is larger than what stands in the film."""

    def is_apart(i: str) -> bool:
        with tempfile.TemporaryDirectory() as here:
            try:
                with_room(dataclasses.replace(case, room={i: case.room[i]}), Path(here))
            except Trouble:
                return False
        return True

    return dataclasses.replace(case, room={i: corners for i, corners in case.room.items() if is_apart(i)})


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

    def __init__(self, case: Case, folder: Path, at: float | None = None) -> None:
        _check_rebuilt(case, folder)
        case = settled(case)
        self.case, self.folder, self.begin = case, folder, case.scene.t0
        self.scene, self.assets, self.values = case.scene, case.assets, dict(case.params.values)
        self.gravity = -float(mujoco.MjModel.from_xml_path(str(case.scene.xml)).opt.gravity[2])
        if at is not None:
            still = {name: dict.fromkeys(case.scene.pos0, np.zeros(3)) for name in ("linvel0", "angvel0")}
            left = max(case.scene.t0 + case.scene.duration - at, SHORTEST)
            self.scene = dataclasses.replace(case.scene, t0=at, duration=left, **still)
        self.places = places(dataclasses.replace(case, scene=self.scene))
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
        self.values = {name: q for name, q in self.values.items() if names_in(name) <= known_names(self.scene)}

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
            clock = scene.driver_t | {i: self.begin + (scene.driver_t[i] - self.begin) / factor}
            self.scene = dataclasses.replace(scene, driver_t=clock)
        elif i in scene.linvel0:
            self.throw(i, {name: getattr(scene, f"{name}0")[i] * factor for name in ("linvel", "angvel")})
        else:
            rope = next(r for r in scene.ropes if r.id == i)
            faster = dataclasses.replace(rope, speed=rope.speed * factor, drift=[x * factor for x in rope.drift])
            self._set_ropes({i: faster})

    def throw(self, i: str, its: Mapping[str, Any]) -> None:
        """What it is given of `linvel` and `angvel` at the start."""
        given = {f"{name}0": np.asarray(its[name]) for name in ("linvel", "angvel") if name in its}
        self.scene = dataclasses.replace(self.scene, **{k: getattr(self.scene, k) | {i: x} for k, x in given.items()})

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
        if kind in ROLLS:
            surface = self._own_surface(i, surface)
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
        self.throw(i, new)

    def _own_surface(self, i: str, like: str) -> str:
        """One that touches as `like` does, and on which what rolls comes to rest: a block has no number for that."""
        others = {other: other for other in (*self.scene.surfaces.values(), "support")} | {i: like}
        for other, as_other in others.items():
            for what in ("friction", "restitution", "rolling"):
                known = self.values.get(f"/pairs/{'__'.join(sorted((like, as_other)))}:{what}")
                value = max(known.value if known else 0.0, priors.ROLLING[0] if what == "rolling" else 0.0)
                if known or what == "rolling":
                    name = f"/pairs/{'__'.join(sorted((i, other)))}:{what}"
                    self.values = _with_numbers(Params(self.values), {name: value}).values
        return i

    def stand(self, i: str, corners: Sequence[Sequence[float]]) -> None:
        """Something fixed that touches like the table."""
        body = mesh.hull(np.asarray(corners))
        file = self._new_mesh(f"{i}-solid.obj")
        mesh.write_obj(file, body)
        fixed = Asset(i, "static", [Shape("convex", mesh=file.name)], file.name, 0.0, [0.0] * 3, surface="support")
        items = [*(a for a in self.assets.items if a.id != i), fixed]
        self.assets = dataclasses.replace(self.assets, items=items)
        self.places[i] = np.zeros(3), np.array([1.0, 0, 0, 0])
        rows = {"roles": "static", "surfaces": "support"}
        self.scene = dataclasses.replace(self.scene, **{k: getattr(self.scene, k) | {i: x} for k, x in rows.items()})

    def finish(self, seconds: float | None = None, gravity: float | None = None) -> Case:
        """The new case. What is left out stays as it was."""
        seconds = self.scene.duration if seconds is None else seconds
        gravity = self.gravity if gravity is None else gravity
        scene, moving = self.scene, [i for i, role in self.scene.roles.items() if role == "dynamic"]
        rigid = [i for i in moving if i not in scene.soft]
        ways = {i: _until(scene.t0 + seconds, scene, i) for i in scene.driver_t}
        xml = mjcf.write(self.folder / "scene" / "mjcf", self.assets, self.places)
        if gravity != geom.GRAVITY:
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
        params = dataclasses.replace(self.case.params, values=self.values)
        made = dataclasses.replace(self.case, scene=scene, params=params, assets=self.assets)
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
            en, ko = named(self.case.names, i).values()
            said = (
                f"{with_particle(ko, '은', '는')} 부드러운 물건이라 바닥을 따라 옮길 수만 있고 들어 올릴 수는 없습니다."
            )
            raise impossible("soft", f"The {en} is soft: it can be moved along the table, but not lifted.", said)

    def _check_upright(self, i: str, step: np.ndarray) -> None:
        if np.degrees(np.arccos(np.clip(geom.quat_to_mat(step)[2, 2], -1, 1))) > TILTED:
            en, ko = named(self.case.names, i).values()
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
        one, two = (_described(mujoco.MjModel.from_xml_path(str(file))) for file in files)
    if not all(a.shape == b.shape and np.allclose(a, b, rtol=1e-5, atol=1e-7) for a, b in zip(one, two, strict=True)):
        raise impossible(
            "old_scene",
            "An older version put this scene together: its numbers can be changed, its things cannot. Make the scene again to move them.",
            "예전 버전으로 만든 장면이라 숫자는 바꿀 수 있지만 물건은 바꿀 수 없습니다. 장면을 다시 만들면 옮길 수 있습니다.",
        )


def _described(model: mujoco.MjModel) -> list[np.ndarray]:
    """What a compiled scene says about its bodies and their shapes, whoever wrote the file and in whichever order it names its meshes."""
    meshes = [
        slice(model.mesh_vertadr[k], model.mesh_vertadr[k] + model.mesh_vertnum[k]) for k in model.geom_dataid if k >= 0
    ]
    corners = np.concatenate([np.empty((0, 3)), *(model.mesh_vert[rows] for rows in meshes)])
    round_edges = model.geom_user.sum(1)  # without boxes there is no such column
    return [corners, round_edges, *(getattr(model, name) for name in DESCRIBES)]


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
