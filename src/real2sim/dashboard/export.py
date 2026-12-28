"""A finished run as the live stage needs it. Nothing is computed anew: it is the run's own scene, numbers and look in other files.

    world.json         what is drawn: camera, room, lamps, look, and every thing where it stands at the start
    engine.json        what MuJoCo is told besides, as `Simulator._with` tells it for a run; there is none of a scene that it cannot compute
    plate.png          the empty room, as the camera saw it; where a thing never left its place, what is around goes on
    room/<thing>.jpg   a flat part of the room seen straight on, and beyond the borders of the film: there it goes on as in a mirror
    mesh/<thing>.bin   a drawn mesh, see `pack`: position, normal, uv, index; its groups in the head
    texture/<file>     as the look has it
    motion.bin         the run's own motion, see `pack`: poses (T, B, 7) of `things`, position and quaternion
    model/model.xml    the scene for any MuJoCo, with its numbers in it, and model/drivers.json: {id: {t, pos, quat}}

Each file is made when it is first asked for and kept in the cache under the key of what it was made from.
"""

from __future__ import annotations

import functools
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

from ..contract import Appearance, Assets, Camera, Frames, Params, Rollout, Scene, geom, media, mesh, placed
from ..contract.artifacts import Material
from . import Trouble, backdrop, kept
from .media import slower

MOTION_HZ = 120  # samples of `motion.bin` in a second as the film is played, at most: twice as many as a screen shows
STILL_M, STILL_RAD = 5e-4, 4e-3  # what moves less than this before a driver touches anything stands still at the start
AROUND = 0.12  # m
BESIDE = 0.016  # picture widths: so near to a thing that never left its place the table has its shade
DARK = 1e-3  # added to light before its logarithm
MENDED = 15_000  # px of table that nobody saw: with more of them it is mended in a smaller picture, which takes a tenth of the time
MENDED_PX = 640  # width of that picture, at least
GAP = 0.004  # picture widths left out between two parts of the room: their edges are known no better
NEAR_PX, BLURS = 4, (24, 72, 216)  # px of `room/<thing>.jpg`
COARSE = 8  # the wide blurs are made on a picture that many times smaller
ROOM_PX = 1024  # the longer side of `room/<thing>.jpg`
BEHIND = "behind"  # what the picture of the room behind the table stands on, where nobody has measured a wall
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


def _in(folder: Path, name: str) -> Path:
    """A file of this folder. Joined to it an absolute path would take the folder's place, and a link would lead out of it."""
    path = (folder / name).resolve()
    if not path.is_file() or not path.is_relative_to(folder.resolve()):
        raise _nothing()
    return path


def prepare(parts: Parts) -> None:
    """Makes all that is drawn of a scene, and last what an engine is told, so that nobody waits for it."""
    world = json.loads(file(parts, "world.json").read_text())
    room, things = world["room"], world["things"]
    pictures = [its["picture"] for its in [room["table"] or {}, *room["things"]] if "picture" in its]
    meshes = [f"mesh/{its['id']}.bin" for its in [*things, *room["things"]]]
    for name in (room["plate"], *pictures, *meshes, "engine.json", "model/drivers.json"):
        file(parts, name)


def _nothing() -> Trouble:
    return Trouble(404, "no_such_file", "This scene has no such file.", "이 장면에는 그런 파일이 없습니다.")


def _folder(parts: Parts) -> Path:
    made_from = sorted(f"{kind} {folder.resolve()}" for kind, folder in parts.items())
    code = Path(__file__).read_bytes() + Path(backdrop.__file__).read_bytes()
    return kept("scenes", hashlib.sha256(repr(made_from).encode() + code).hexdigest()[:24])


@functools.lru_cache(maxsize=12)
def _read(kind: type[Any], folder: Path) -> Any:
    """An artifact, read once: its files never change."""
    return kind.load(folder)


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
    import mujoco

    camera, look = _read(Camera, parts["camera"]), _read(Appearance, parts["appearance"])
    numbers = {name: q.value for name, q in _read(Params, parts["params"]).values.items()}
    scene = placed(_read(Scene, parts["scene"]), numbers)
    spec = mujoco.MjSpec.from_file(str(scene.xml))
    target.write_text(
        json.dumps(
            {
                "t0": scene.t0,
                "seconds": scene.duration,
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
                    "table": _table(parts, camera),
                    "things": room(parts, camera),
                },
                "lights": [asdict(light) for light in look.lights],
                "materials": {name: _paint(material) for name, material in look.materials.items()},
                "things": [_thing(scene, spec, i) for i in scene.roles],
            }
        )
    )


def _thing(scene: Scene, spec: Any, i: str) -> dict[str, Any]:
    """Its place at the start and its shapes as in `scene.xml`, which cast its shade. What bends has neither: its mesh says all."""
    its = {"id": i, "role": scene.roles[i], "surface": scene.surfaces[i], "bends": i in scene.soft0}
    if its["bends"]:
        return its | {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0], "shapes": []}
    body = spec.body(i)
    pos, quat = (scene.pos0[i], scene.quat0[i]) if i in scene.pos0 else (body.pos, body.quat)
    shapes = [_shape(spec, scene.xml.parent, geometry) for geometry in body.geoms]
    return its | {"pos": pos.tolist(), "quat": quat.tolist(), "shapes": shapes}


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


def _engine(parts: Parts, _: str, target: Path) -> None:
    """The settings, the numbers of every pair of surfaces, and of every body its weight and how it moves at first. How the adapter makes a
    model of that, `web/stage/model.js` does as well."""
    from ..engines import mujoco as adapter
    from ..sysid import priors

    scene, rollout = _read(Scene, parts["scene"]), _read(Rollout, parts["rollout"])
    if scene.soft or scene.ropes:
        raise Trouble(501, "bends", "Soft things cannot be moved yet.", "부드러운 물건은 아직 움직일 수 없습니다.")
    simulator = adapter.Simulator(scene, _read(Params, parts["params"]), adapter.Settings(), 1)
    values, start = simulator.values, placed(scene, simulator.values)
    model, things = simulator._with(values), {}
    for i in scene.roles:
        body, moves = model.body(i), i in start.pos0
        things[i] = {
            "linvel": (start.linvel0[i] if moves else np.zeros(3)).tolist(),
            "angvel": (start.angvel0[i] if moves else np.zeros(3)).tolist(),
            "density": values.get(f"/objects/{i}:density", adapter.DENSITY),
            "mass": float(body.mass[0]),
            "inertia": body.inertia.tolist(),
            "centre": {"pos": body.ipos.tolist(), "quat": body.iquat.tolist()},
        }
    pairs = {
        name.removeprefix("/pairs/"): [
            values[f"{name}:friction"], *(values.get(f"{name}:{kind}", 0.0) for kind in ("restitution", "rolling"))
        ]
        for name in sorted(set(simulator.surfaces))
    }  # fmt: skip
    guess = [priors.guess("unknown", "unknown")[0].value, 0.0, 0.0]  # for two surfaces of which the scene knows nothing
    # m, for something round that somebody puts in, as `tries.changes` has it
    rolling = priors.ROLLING[0] if "rolling" in adapter.POSSIBLE else 0.0
    engine = asdict(simulator.settings) | {"dt": simulator.dt, "steps": simulator.steps, "hz": scene.record_hz}
    engine |= {"near": adapter.contact.NEAR, "gravity": model.opt.gravity.tolist(), "pairs": pairs}
    engine |= {"guess": guess, "rolling": rolling}
    target.write_text(json.dumps({"rests": _rests(scene, rollout), "engine": engine, "things": things}))


def _shape(spec: Any, folder: Path, geometry: Any) -> dict[str, Any]:
    """`size` as MuJoCo has it, halves; `rounding` of a box is part of its size."""
    kind = geometry.type.name.removeprefix("mjGEOM_").lower()
    made = {"kind": kind, "pos": geometry.pos.tolist(), "quat": geometry.quat.tolist(), "size": geometry.size.tolist()}
    if kind == "box":
        made["rounding"] = float(geometry.userdata[0]) if len(geometry.userdata) else 0.0
    if kind == "mesh":
        shape = mesh.read_obj(folder / spec.meshdir / spec.mesh(geometry.meshname).file)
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


def _table(parts: Parts, camera: Camera) -> dict[str, Any] | None:
    seen = _shows(parts, "support")
    return {"picture": "room/support.jpg", "chart": _table_chart(camera, seen).tolist()} if seen.any() else None


def room(parts: Parts, camera: Camera) -> list[dict[str, Any]]:
    """What stands around and was never touched. `solid`: the corners of its hull, when that is the thing itself; what is behind the end of a
    table nobody knows, so its picture holds nothing. `chart`: which row and column of `picture` shows a place (x, y, z, 1) of something flat,
    as shares. `plain`: the mean of the linear light of anything else."""
    made, plate = [], _read(Appearance, parts["appearance"]).plate
    for i, path in _things(parts).items():
        if _role(parts, i) == "background":
            shape = mesh.read_obj(path)
            its = {"id": i, "solid": None if i == BEHIND else _solid(shape, camera.T()[:3, 3])}
            if (chart := _chart(shape.vertices)) is not None:
                its |= {"picture": f"room/{i}.jpg", "chart": chart.tolist()}
            elif plate is not None and (shows := _shows(parts, i)).any():
                its["plain"] = plate[shows].mean(0).tolist()
            made.append(its)
    return made


def _chart(points: np.ndarray) -> np.ndarray | None:
    """(2, 4) for something flat, whose upper edge is up in the picture; None for anything else."""
    middle = points.mean(0)
    _, sizes, axes = np.linalg.svd(points - middle, full_matrices=False)
    if sizes[-1] > 1e-6:
        return None
    across = axes[2]
    right = np.cross([0, 0, 1.0], across) if abs(across[2]) < 0.9 else np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    rows = []
    for way in (right, np.cross(across, right)):
        far = points @ way
        rows.append(np.append(way, -far.min()) / np.ptp(far))
    return np.array(rows)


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
    return [_read(Assets, parts[kind]) for kind in ("assets", "shapes") if kind in parts]


def _things(parts: Parts) -> dict[str, Path]:
    behind = file(parts, f"room/{BEHIND}.obj")
    return _measured(parts) | ({BEHIND: behind} if behind.stat().st_size else {})


def _measured(parts: Parts) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for assets in _assets(parts):
        for item in assets.items:
            found.setdefault(item.id, assets.visual_path(item.id))
    return found


def _role(parts: Parts, thing: str) -> str:
    roles = (item.role for assets in _assets(parts) for item in assets.items if item.id == thing)
    return next(roles, "background")


def _behind(parts: Parts, _: str, target: Path) -> None:
    """What stands at the end of the table when nobody has measured it; an empty file when somebody has, or nobody knows where the things go."""
    if "rollout" not in parts:
        return target.touch()
    look, rollout = _read(Appearance, parts["appearance"]), _read(Rollout, parts["rollout"])
    around = [mesh.read_obj(path) for i, path in _measured(parts).items() if _role(parts, i) == "background"]
    walls = [shape for shape in around if _stands(shape)]
    ways = [*rollout.pos.values(), *(nodes.mean(1) for nodes in rollout.soft.values())]
    places = np.concatenate([way[:: max(1, len(way) // 50)] for way in ways])
    made = look.plate is not None and backdrop.upright(look.plate, _read(Camera, parts["camera"]), places, walls)
    if made:
        mesh.write_obj(target, made)
    else:
        target.touch()


def _stands(shape: mesh.Mesh) -> bool:
    """Whether it is flat and upright, as a wall is."""
    _, sizes, axes = np.linalg.svd(shape.vertices - shape.vertices.mean(0), full_matrices=False)
    return bool(sizes[-1] < 0.02 * sizes[0] and abs(axes[2][2]) < 0.2)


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
    look = _read(Appearance, parts["appearance"])
    if look.plate is None:
        raise _nothing()
    _write(target, look.camera.to_display(_mended(look, _shows(parts, "support"))), "png")


def _write(target: Path, picture: np.ndarray, kind: str, **how: Any) -> None:
    with target.open("wb") as out:
        media.Image.fromarray(np.round(np.clip(picture, 0, 1) * 255).astype(np.uint8)).save(out, kind, **how)


def _shows(parts: Parts, thing: str) -> np.ndarray:
    """(H, W) bool: where the film's camera sees this part of the room, without its edges, which nobody knows to the pixel."""
    from ..plate.fill import away_from

    which = media.Image.open(file(parts, "room/which.png"))
    return away_from(np.asarray(which) != _around(parts).index(thing) + 1) > GAP * which.width


def _around(parts: Parts) -> list[str]:
    """The parts of the room: the table first."""
    return ["support", *(i for i in _things(parts) if _role(parts, i) == "background")]


def _which(parts: Parts, _: str, target: Path) -> None:
    """In every pixel the number of the part of the room that is nearest there, counted from 1 as in `_around`; 0 where there is none."""
    import cv2

    camera = _read(Camera, parts["camera"])
    width, height = camera.size
    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.stack([x, y, np.ones_like(x)], -1) @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    eye = camera.T()[:3, 3]
    nearest = np.where(rays[..., 2] < 0, eye[2] / np.maximum(-rays[..., 2], 1e-9), np.inf)
    which = np.isfinite(nearest).astype(np.uint8)
    for number, thing in enumerate(_around(parts)[1:], 2):
        shape = mesh.read_obj(_things(parts)[thing])
        for face in shape.vertices[shape.faces]:
            pixels, depth = camera.project(face)
            if depth.min() <= 0:
                continue
            left, top = np.clip(np.floor(pixels.min(0)), 0, camera.size).astype(int)
            right, below = np.clip(np.ceil(pixels.max(0)) + 1, 0, camera.size).astype(int)
            if left >= right or top >= below:
                continue
            here = np.s_[top:below, left:right]
            covered = np.zeros((below - top, right - left), np.uint8)
            cv2.fillConvexPoly(covered, np.round(np.clip(pixels, -1e4, 1e4) - [left, top] - 0.5).astype(np.int32), 1)
            across = np.cross(face[1] - face[0], face[2] - face[0])
            with np.errstate(divide="ignore", invalid="ignore"):
                far = across @ (face[0] - eye) / (rays[here] @ across)
            nearer = (covered > 0) & (far < nearest[here] - 1e-4)
            nearest[here][nearer], which[here][nearer] = far[nearer], number
    with target.open("wb") as out:
        media.Image.fromarray(which).save(out, "png")


def _mended(look: Appearance, table: np.ndarray) -> np.ndarray:
    """The plate with the table whole again where things stood from first to last. Where that is much, what changes is found in a smaller picture;
    the plate keeps its own finest detail."""
    import cv2

    plate, count = np.asarray(look.plate, np.float32), look.plate_count
    if count is None or not (count == 0).any():
        return plate
    height, width = table.shape
    wide = max(MENDED_PX, round(width * (MENDED / (table & (count == 0)).sum().clip(1)) ** 0.5))
    if wide >= width:
        return _whole(plate, count == 0, count < 0.95 * count.max(), table)
    size = wide, round(wide * height / width)
    small = lambda x: cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA)
    before = small(plate)
    after = _whole(before, small(count == 0) > 0, small(count < 0.95 * count.max()) > 0, small(table) > 0.999)
    change = np.log(np.maximum(after, 0) + DARK) - np.log(np.maximum(before, 0) + DARK)
    share = np.exp(cv2.resize(change, (width, height), interpolation=cv2.INTER_LINEAR))
    return np.maximum((np.maximum(plate, 0) + DARK) * share - DARK, 0)


def _whole(plate: np.ndarray, never: np.ndarray, covered: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Nobody saw the table where it was `never` free, and what is seen right beside that has the shade and the glow of the things on it: its even
    light comes from farther off, its grain from the wood around. `covered`: things were there for a while."""
    from ..plate.fill import away_from, continued, invent, smooth

    width = table.shape[1]
    beside = away_from(never) / width
    seen, clear = table & (beside > BESIDE), table & (beside > 1.5 * BESIDE) & ~(covered & (beside < 4 * BESIDE))
    if not clear.any():
        return plate
    blur = max(0.01 * width, 3)
    own, even = (np.log(smooth(plate, where, blur) + DARK).astype(np.float64) for where in (seen, clear))
    even = continued(np.where(clear[..., None], even, 0), table & ~clear, clear)
    share = np.clip(away_from(clear) / (BESIDE * width), 0, 1)[..., None] * table[..., None]
    evened = np.exp(np.log(np.maximum(plate, 0) + DARK) + share * (even - own)) - DARK
    return invent(np.maximum(evened, 0).astype(np.float32), seen | ~table, table)


def _room_picture(parts: Parts, name: str, target: Path) -> None:
    """Seen straight on, as far as the film shows it. Around that it goes on without detail, the farther the less."""
    import cv2
    from scipy.ndimage import distance_transform_edt

    from ..plate.fill import smooth

    thing, camera = name.removeprefix("room/").removesuffix(".jpg"), _read(Camera, parts["camera"])
    if thing not in _around(parts):
        raise _nothing()
    shows = _shows(parts, thing)
    path = _things(parts).get(thing)
    points = mesh.read_obj(path).vertices if path else np.zeros((1, 3))
    chart = _chart(points) if path else _table_chart(camera, shows)
    if chart is None or not shows.any():
        raise _nothing()
    long = np.linalg.norm(chart[:, :3], axis=1)  # shares per metre
    height, width = (max(int(ROOM_PX * min(long) / one), 1) for one in long[::-1])
    column, row = np.meshgrid((np.arange(width) + 0.5) / width, 1 - (np.arange(height) + 0.5) / height)
    ways = chart[:, :3] / long[:, None] ** 2
    across = np.cross(*ways) / np.linalg.norm(np.cross(*ways))
    pixels, _ = camera.project(np.stack([column, row], -1) @ ways - chart[:, 3] @ ways + across * (across @ points[0]))
    where = np.nan_to_num(pixels, nan=-1e4).astype(np.float32) - 0.5
    plate = media.read_image(file(parts, "plate.png")).astype(np.float32)
    inside = (where >= 0).all(-1) & (where <= np.array(camera.size) - 1).all(-1)
    known = inside & (cv2.remap(shows.astype(np.uint8), where, None, cv2.INTER_NEAREST) > 0)
    seen, away = cv2.remap(plate, where, None, cv2.INTER_LINEAR), distance_transform_edt(~known).astype(np.float32)
    made = np.where(known[..., None], seen, smooth(seen, known, NEAR_PX))
    small = (max(width // COARSE, 1), max(height // COARSE, 1))
    share = cv2.resize(known.astype(np.float32), small, interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(np.where(known[..., None], seen, 0), small, interpolation=cv2.INTER_AREA)
    coarse = coarse / np.maximum(share, 1e-3)[..., None]
    for blur in BLURS:
        weight = np.clip(3 * away / blur - 0.5, 0, 1)[..., None]
        farther = cv2.resize(
            smooth(coarse, share > 0.5, blur / COARSE), (width, height), interpolation=cv2.INTER_LINEAR
        )
        made = made * (1 - weight) + farther * weight
    _write(target, made / 255, "jpeg", quality=90)


def _table_chart(camera: Camera, table: np.ndarray) -> np.ndarray:
    """As `_chart`, for as much of the table as the film shows and half as much again around it."""
    y, x = np.nonzero(table)
    pick = slice(None, None, max(1, len(x) // 5000))
    pixels = np.stack([x[pick] + 0.5, y[pick] + 0.5, np.ones(len(x[pick]))])
    rays = camera.T()[:3, :3] @ np.linalg.inv(camera.K) @ pixels
    eye = camera.T()[:3, 3]
    places = (eye[:, None] - rays * eye[2] / rays[2])[:2]
    low, high = np.percentile(places, 1, axis=1), np.percentile(places, 99, axis=1)
    low, size = low - 0.25 * (high - low), 1.5 * (high - low)
    return np.column_stack([np.diag(1 / size), np.zeros(2), -low / size])


def _texture(parts: Parts, name: str, target: Path) -> None:
    textures = _read(Appearance, parts["appearance"]).textures
    if textures is None:
        raise _nothing()
    shutil.copyfile(_in(Path(textures), name.removeprefix("texture/")), target)


def _motion(parts: Parts, _: str, target: Path) -> None:
    rollout, film = _read(Rollout, parts["rollout"]), _read(Frames, parts["frames"])
    every = max(1, round(1 / (rollout.t[1] - rollout.t[0]) / (MOTION_HZ * slower(film.t))))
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

    scene = _read(Scene, parts["scene"])
    simulator = Written(scene, _read(Params, parts["params"]), adapter.Settings(), 1)
    start = placed(scene, simulator.values)
    simulator.spec.copy_back(simulator._with(simulator.values))
    simulator.spec.stat.meaninertia = np.nan  # MuJoCo no longer reads it, and says so
    for i in scene.pos0:
        simulator.spec.body(i).pos, simulator.spec.body(i).quat = start.pos0[i], start.quat0[i]
    for its in room(parts, _read(Camera, parts["camera"])):
        if its["solid"]:
            _stand(simulator.spec, its["id"], np.array(its["solid"]), simulator.spec.pairs)
    target.write_text(simulator.spec.to_xml())


def _stand(spec: Any, name: str, corners: np.ndarray, pairs: list[Any]) -> None:
    """Something of the room as a fixed body that holds things as the table does."""
    spec.add_mesh(name=name, uservert=corners.ravel())
    shape = spec.worldbody.add_body(name=name).add_geom(name=name, contype=0, conaffinity=0)
    shape.type, shape.meshname = type(shape.type).mjGEOM_MESH, name
    for pair in [pair for pair in pairs if pair.geomname1.partition("/")[0] == "support"]:
        rounding = float(pair.geomname1.partition("/")[2] or 0)
        its = {key: getattr(pair, key) for key in ("condim", "friction", "solref", "solreffriction", "solimp")}
        spec.add_pair(geomname1=name, geomname2=pair.geomname2, margin=pair.margin - rounding, **its)


def _model_file(parts: Parts, name: str, target: Path) -> None:
    shutil.copyfile(_in(_read(Scene, parts["scene"]).xml.parent, name.removeprefix("model/")), target)


def _drivers(parts: Parts, _: str, target: Path) -> None:
    params = _read(Params, parts["params"])
    scene = placed(_read(Scene, parts["scene"]), {name: q.value for name, q in params.values.items()})
    tables = {"t": scene.driver_t, "pos": scene.driver_pos, "quat": scene.driver_quat}
    target.write_text(
        json.dumps({i: {name: table[i].tolist() for name, table in tables.items()} for i in scene.driver_t})
    )


Maker = Callable[[Parts, str, Path], None]
MAKERS: dict[str, Maker] = {
    "world.json": _world,
    "engine.json": _engine,
    "plate.png": _plate,
    "room/which.png": _which,
    f"room/{BEHIND}.obj": _behind,
    "motion.bin": _motion,
    "model/model.xml": _model,
    "model/drivers.json": _drivers,
}
FAMILIES: dict[str, Maker] = {"room/": _room_picture, "mesh/": _mesh, "texture/": _texture, "model/": _model_file}
