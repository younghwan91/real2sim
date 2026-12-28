"""A finished run as the live stage needs it. Nothing is computed anew: it is the run's own scene, numbers and look in other files.

    world.json         camera, room, lamps, things, and what the engine is told, as `Simulator._with` tells it for a run
    plate.png          the empty room, as the camera saw it
    mesh/<thing>.bin   a drawn mesh, see `pack`: position, normal, uv, index; its groups in the head
    texture/<file>     as the look has it
    motion.bin         the run's own motion, see `pack`: poses (T, B, 7) of `things`, position and quaternion
    model/model.xml    the scene for any MuJoCo, with its numbers in it, and model/drivers.json: {id: {t, pos, quat}}

Each file is made when it is first asked for and kept in the cache under the key of what it was made from.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Appearance, Assets, Camera, Params, Rollout, Scene, geom, media, mesh, placed
from ..contract.artifacts import Material
from . import Trouble, kept

MOTION_HZ = 120  # samples per second of `motion.bin`, at most: twice as many as a screen shows
STILL_M, STILL_RAD = 5e-4, 4e-3  # what moves less than this before a driver touches anything stands still at the start
AROUND = 0.12  # m
THICK = 0.03  # m; so far behind its picture something flat ends, a wall for example
ROUND = 0.1  # share by which the hull of a thing in the room may be larger than the thing and still stand for it

Parts = dict[str, Path]


def file(parts: Parts, name: str) -> Path:
    """The file `name` of the scene that was made from `parts`, an artifact type -> its directory."""
    maker = MAKERS.get(name) or next((make for start, make in FAMILIES.items() if name.startswith(start)), None)
    if maker is None or ".." in Path(name).parts:
        raise _nothing()
    target = _folder(parts) / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{uuid.uuid4().hex}.part")
        try:
            maker(parts, name, part)
            os.replace(part, target)
        finally:
            part.unlink(missing_ok=True)
    return target


def _nothing() -> Trouble:
    return Trouble(404, "no_such_file", "This scene has no such file.", "이 장면에는 그런 파일이 없습니다.")


def _folder(parts: Parts) -> Path:
    made_from = sorted(f"{kind} {folder.resolve()}" for kind, folder in parts.items())
    code = Path(__file__).read_bytes()
    return kept("scenes", hashlib.sha256(repr(made_from).encode() + code).hexdigest()[:24])


def pack(target: Path, head: dict[str, Any], **arrays: np.ndarray) -> None:
    """Little-endian: the length of the head as uint32, the head as JSON, then the arrays, each at a multiple of 8 bytes. The head
    says under `arrays` for every one of them its `type`, its `shape` and where it begins, counted from the end of the head."""
    table, at = {}, 0
    for name, array in arrays.items():
        table[name] = {"type": array.dtype.name, "shape": list(array.shape), "at": at}
        at += -(-array.nbytes // 8) * 8
    text = json.dumps(head | {"arrays": table}).encode()
    text += b" " * (-(4 + len(text)) % 8)
    with target.open("wb") as out:
        out.write(np.uint32(len(text)).astype("<u4").tobytes() + text)
        for array in arrays.values():
            body = np.ascontiguousarray(array, array.dtype.newbyteorder("<")).tobytes()
            out.write(body + bytes(-len(body) % 8))


# --- the world --------------------------------------------------------------------------------------


def _world(parts: Parts, _: str, target: Path) -> None:
    camera, scene, params = Camera.load(parts["camera"]), Scene.load(parts["scene"]), Params.load(parts["params"])
    look, rollout = Appearance.load(parts["appearance"]), Rollout.load(parts["rollout"])
    engine, things = _engine(scene, params)
    target.write_text(
        json.dumps(
            {
                "t0": scene.t0,
                "seconds": scene.duration,
                "rests": _rests(scene, rollout),
                "camera": {
                    "size": list(camera.size),
                    "K": camera.K.tolist(),
                    "T_world_cam": camera.T().tolist(),
                    "colors": look.camera.colors,
                    "curve": look.camera.curve,
                },
                "room": {
                    "plate": "plate.png",
                    "glow": _glow(camera, look, scene),
                    "support": scene.support,
                    "things": _room(parts, camera),
                },
                "lights": [asdict(light) for light in look.lights],
                "materials": {name: _paint(material) for name, material in look.materials.items()},
                "engine": engine,
                "things": things,
            }
        )
    )


def _glow(camera: Camera, look: Appearance, scene: Scene) -> list[float]:
    """What the table sends back at the things: the mean of its linear light within `AROUND` of them, as the film shows it."""
    x, y = np.meshgrid(*[np.linspace(-AROUND, AROUND, 21)] * 2)
    places = np.concatenate([[*pos[:2], 0] + np.stack([x, y, 0 * x], -1).reshape(-1, 3) for pos in scene.pos0.values()])
    pixels, _ = camera.project(places)
    there = np.isfinite(pixels).all(1) & (pixels >= 0).all(1) & (pixels < camera.size).all(1)
    if look.plate is None or not there.any():
        return [0.1, 0.1, 0.1]
    column, row = pixels[there].astype(int).T
    return look.plate[row, column].mean(0).tolist()


def _paint(material: Material) -> dict[str, Any]:
    texture = material.base_color_texture
    return {
        "color": material.base_color,
        "texture": f"texture/{texture}" if texture else None,
        **{name: getattr(material, name) for name in ("roughness", "ior", "metallic", "coat", "through")},
    }


def _engine(scene: Scene, params: Params) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """What MuJoCo is told: the settings and the numbers of every pair of surfaces, and every body with its shapes as in `scene.xml`.
    How the adapter makes a model of that, `web/stage/model.js` does as well."""
    import mujoco

    from ..engines import mujoco as adapter

    if scene.soft or scene.ropes:
        raise Trouble(501, "bends", "Soft things cannot be moved yet.", "휘는 물체는 아직 움직일 수 없습니다.")
    simulator = adapter.Simulator(scene, params, adapter.Settings(), 1)
    values, start = simulator.values, placed(scene, simulator.values)
    model, spec = simulator._with(values), mujoco.MjSpec.from_file(str(scene.xml))
    things = []
    for i, role in scene.roles.items():
        body, moves = model.body(i), role == "dynamic"
        things.append(
            {
                "id": i,
                "role": role,
                "surface": scene.surfaces[i],
                "pos": (start.pos0[i] if moves else body.pos).tolist(),
                "quat": (start.quat0[i] if moves else body.quat).tolist(),
                "linvel": (start.linvel0[i] if moves else np.zeros(3)).tolist(),
                "angvel": (start.angvel0[i] if moves else np.zeros(3)).tolist(),
                "density": values.get(f"/objects/{i}:density", adapter.DENSITY),
                "mass": float(body.mass[0]),
                "inertia": body.inertia.tolist(),
                "centre": {"pos": body.ipos.tolist(), "quat": body.iquat.tolist()},
                "shapes": [_shape(spec, scene.xml.parent, geometry) for geometry in spec.body(i).geoms],
            }
        )
    numbers = asdict(simulator.settings) | {"dt": simulator.dt, "steps": simulator.steps, "hz": scene.record_hz}
    pairs = {
        name.removeprefix("/pairs/"): [values[f"{name}:friction"], values.get(f"{name}:restitution", 0.0)]
        for name in sorted(set(simulator.surfaces))
    }
    gravity = model.opt.gravity.tolist()
    return numbers | {"near": adapter.contact.NEAR, "gravity": gravity, "pairs": pairs}, things


def _shape(spec: Any, folder: Path, geometry: Any) -> dict[str, Any]:
    """`size` as MuJoCo has it, halves; `rounding` of a box is part of its size."""
    kind = geometry.type.name.removeprefix("mjGEOM_").lower()
    made = {"kind": kind, "pos": geometry.pos.tolist(), "quat": geometry.quat.tolist(), "size": geometry.size.tolist()}
    if kind == "box":
        made["rounding"] = float(geometry.userdata[0]) if len(geometry.userdata) else 0.0
    if kind == "mesh":
        shape = mesh.read_obj(folder / spec.mesh(geometry.meshname).file)
        made |= {"vertices": shape.vertices.tolist(), "faces": shape.faces.tolist()}
    return made


def _rests(scene: Scene, rollout: Rollout) -> bool:
    """Whether everything would stay where it is at the start for as long as the drivers wait."""
    drivers = set(scene.driver_t)
    touched = [c["t"] for c in rollout.contacts if {c["a"], c["b"]} & drivers]
    before = rollout.t < min([*touched, scene.t0 + 1.0])
    return all(
        np.ptp(rollout.pos[i][before], axis=0).max(initial=0) < STILL_M
        and geom.quat_angle(rollout.quat[i][before], rollout.quat[i][:1]).max(initial=0) < STILL_RAD
        for i in scene.pos0
    )


def _room(parts: Parts, camera: Camera) -> list[dict[str, Any]]:
    """What stands around and was never touched. `solid`: the corners of its hull, when that is the thing itself."""
    return [
        {"id": i, "solid": _solid(mesh.read_obj(path), camera.T()[:3, 3])}
        for i, path in _things(parts).items()
        if _role(parts, i) == "background"
    ]


def _solid(shape: mesh.Mesh, eye: np.ndarray) -> list[list[float]] | None:
    """Something flat gets a back that the film's camera did not see."""
    from scipy.spatial import ConvexHull

    points = shape.vertices
    middle = points.mean(0)
    _, sizes, (*_, across) = np.linalg.svd(points - middle, full_matrices=False)
    if sizes[-1] < 1e-6:
        behind = across * THICK * (1 if across @ (middle - eye) > 0 else -1)
        return np.concatenate([points, points + behind]).tolist()
    hull = ConvexHull(points)
    return points[hull.vertices].tolist() if mesh.solid(shape)[0] > (1 - ROUND) * hull.volume else None


# --- what is drawn ----------------------------------------------------------------------------------


def _assets(parts: Parts) -> list[Assets]:
    """Those with the last look, and those that the scene was made from: only they may know what stands around."""
    return [Assets.load(parts[kind]) for kind in ("assets", "shapes") if kind in parts]


def _things(parts: Parts) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for assets in _assets(parts):
        for item in assets.items:
            found.setdefault(item.id, assets.visual_path(item.id))
    return found


def _role(parts: Parts, thing: str) -> str:
    return next(item.role for assets in _assets(parts) for item in assets.items if item.id == thing)


def _mesh(parts: Parts, name: str, target: Path) -> None:
    from ..render.parts import read

    path = _things(parts).get(name.removeprefix("mesh/").removesuffix(".bin"))
    if path is None:
        raise _nothing()
    columns, groups, begin = [], [], 0
    for group, part in read(path).items():
        corners = part.faces.reshape(-1)
        uv = np.zeros((len(corners), 2)) if part.uv is None else part.uv.reshape(-1, 2)
        columns.append(np.concatenate([part.vertices[corners], part.normals.reshape(-1, 3), uv], 1))
        groups.append({"name": group, "start": begin, "count": len(corners)})
        begin += len(corners)
    corners, index = np.unique(np.concatenate(columns).astype(np.float32), axis=0, return_inverse=True)
    position, normal, uv = np.split(corners, [3, 6], axis=1)
    pack(target, {"groups": groups}, position=position, normal=normal, uv=uv, index=index.reshape(-1).astype(np.uint32))


def _plate(parts: Parts, _: str, target: Path) -> None:
    look = Appearance.load(parts["appearance"])
    if look.plate is None:
        raise _nothing()
    shown = np.round(look.camera.to_display(look.plate) * 255).astype(np.uint8)
    with target.open("wb") as out:
        media.Image.fromarray(shown).save(out, "png")


def _texture(parts: Parts, name: str, target: Path) -> None:
    textures = Appearance.load(parts["appearance"]).textures
    source = textures and Path(textures) / name.removeprefix("texture/")
    if not source or not source.is_file():
        raise _nothing()
    shutil.copyfile(source, target)


def _motion(parts: Parts, _: str, target: Path) -> None:
    rollout = Rollout.load(parts["rollout"])
    every = max(1, round(1 / (rollout.t[1] - rollout.t[0]) / MOTION_HZ))
    poses = np.stack([np.concatenate([rollout.pos[i], rollout.quat[i]], 1)[::every] for i in rollout.pos], 1)
    head = {"things": list(rollout.pos), "t0": float(rollout.t[0]), "step": float(rollout.t[every] - rollout.t[0])}
    pack(target, head, poses=poses.astype(np.float32))


# --- for MuJoCo -------------------------------------------------------------------------------------


def _model(parts: Parts, _: str, target: Path) -> None:
    from ..engines import mujoco as adapter

    class Written(adapter.Simulator):
        """The adapter's own model, before it is compiled."""

        def _add(self, spec: Any) -> None:
            self.spec = spec

    scene = Scene.load(parts["scene"])
    simulator = Written(scene, Params.load(parts["params"]), adapter.Settings(), 1)
    start = placed(scene, simulator.values)
    simulator.spec.copy_back(simulator._with(simulator.values))
    for i in scene.pos0:
        simulator.spec.body(i).pos, simulator.spec.body(i).quat = start.pos0[i], start.quat0[i]
    target.write_text(simulator.spec.to_xml())


def _model_file(parts: Parts, name: str, target: Path) -> None:
    source = Scene.load(parts["scene"]).xml.parent / name.removeprefix("model/")
    if not source.is_file():
        raise _nothing()
    shutil.copyfile(source, target)


def _drivers(parts: Parts, _: str, target: Path) -> None:
    params = Params.load(parts["params"])
    scene = placed(Scene.load(parts["scene"]), {name: q.value for name, q in params.values.items()})
    tables = {"t": scene.driver_t, "pos": scene.driver_pos, "quat": scene.driver_quat}
    target.write_text(
        json.dumps({i: {name: table[i].tolist() for name, table in tables.items()} for i in scene.driver_t})
    )


Maker = Callable[[Parts, str, Path], None]
MAKERS: dict[str, Maker] = {
    "world.json": _world,
    "plate.png": _plate,
    "motion.bin": _motion,
    "model/model.xml": _model,
    "model/drivers.json": _drivers,
}
FAMILIES: dict[str, Maker] = {"mesh/": _mesh, "texture/": _texture, "model/": _model_file}
