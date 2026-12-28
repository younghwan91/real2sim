"""`softshape.build`: pillows, the weight above them and the room around them, from one still picture and a few frames after it.

The recipe's `objects` say what each thing is; what a thing needs beyond the usual entries:

    { id = "pillow", ..., role = "dynamic", material = "pillow", sewn = { panel = [0.508, 0.66], gathered = 0.08, cover_m = 0.0003,
      cord_m = 0.0042, piping = [[0, 558], [405, 574], [727, 626]] } }           # pixels near its piping, from the left to the right
    { id = "kettlebell", ..., width_m = 0.148 }           # or size_m = [0.148], or mass_kg alone: then the size follows from it
    { id = "strap", ..., role = "drawn", strap = { width_m = 0.025, on = "kettlebell" } }

A pillow with the role `dynamic` becomes a filling of tetrahedra in a loose cover, `sewn = { ..., cover = "tied" }` one body with its cover on
it; one with the role `static` becomes a stiff neighbour of convex slabs. `sewn = { ..., lower_m = 0.007 }` lays the cloth between the front
seam and the weight up to that much lower than the still picture has it, for whoever knows it from something else.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import (
    Asset,
    Assets,
    Camera,
    Clip,
    Job,
    Masks,
    Poses,
    Refused,
    Runtime,
    Shape,
    Soft,
    geom,
    media,
    mesh,
    module,
)

AIR = 0.002  # m, between a loose cover and its filling: as thick as the contact of the two in the engines
UNCERTAIN = np.array([0.01, 0.03, 0.005, 0.05, 0.05, 0.03])  # m, rad: a pillow's place, by judgement


@module(
    "softshape.build",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera},
    outputs={"camera": Camera, "assets": Assets, "poses": Poses},
    params={
        "objects": None,
        "frame": 0,  # the still picture that shows the pillows before anything touches them
        "weight_frames": [
            70,
            76,
            82,
            87,
        ],  # in which the outline of the hanging weight is read, before it touches anything
        "touch_frame": None,  # when the weight first touches a pillow, 88.5 is between two frames: its lowest point lies on the cloth then
        "table": None,  # {front = [[x, y], [x, y]], left = ..., right = ...}: two pixels on each edge of its top that is seen
        "nodes": 3600,  # of a soft body; under a loose cover it reaches into the lip of the seam and needs that many
        "edge_cells": None,  # at least so many cells of a filling through its thickness, near the seam too: 4, or {front = 4, left = 4}
        "cloth_m": None,  # length of the edges of a loose cover; None: about 0.013, as the shape is found
        "readout_s": 0.0,  # rolling shutter; it bends the outline of what moves
    },
    runtime=Runtime(where="modal", cpu=4, memory_gb=8, timeout_s=900),
)
def build(job: Job) -> None:
    from . import room

    clip, masks, camera, want = job.load("clip"), job.load("masks"), job.load("camera"), job.params
    if clip.static_camera is False or camera.T_world_cam.ndim != 2:
        raise Refused("moving_camera", "one still camera is needed")
    beside = job.inputs["camera"] / "points.npz"  # where a camera from before the field `points` has it
    map_file = camera.points or (beside if beside.exists() else None)
    if map_file is None:
        raise Refused("no_points", "the camera has no point map; geometry.start makes one")
    things = _things(want["objects"])
    shown = {i: masks.mask(i)[_row(masks, want["frame"])] for i in masks.ids()}
    weight = _weigh(clip, masks, camera, things, want)
    with np.load(map_file) as z:
        far = z["xyz"][..., 2].astype(float)
    camera, points, notes = _scaled(camera, far, shown, weight, want)
    free = ~np.any(list(shown.values()), 0) & (np.indices(masks.size[::-1])[0] < _top(shown, things) - 60)
    pillows, more = _pillows(clip, camera, things, shown, points, weight, want)
    folder = job.scratch / "meshes"
    folder.mkdir()
    made = _Made(folder)
    _add_pillows(made, camera, pillows, things, weight, want)
    if weight:
        _add_weight(made, weight, things)
    # how far away a wall is, a point map hardly knows. How long a pillow is, the recipe says, and none goes through the wall
    ahead = max(room.wall(points, free), made.behind + 0.005)
    made.write("wall", {"wall": room.upright(ahead)})
    made.items.append(Asset("wall", "background", [], "wall.obj", 0.0, [0.0] * 3, method="upright, from the point map"))
    edges = want["table"] or {}
    top = room.table(camera, edges["front"], edges.get("left"), edges.get("right"), ahead - 0.005) if edges else []
    job.save("camera", camera)
    job.save(
        "assets",
        Assets(
            made.items,
            folder,
            True,
            0.02,
            made.nodes,
            made.cells,
            follow_nodes=made.follow,
            follow_weights=made.shares,
            cover_nodes={i: x for i, (x, _, _) in made.covers.items()},
            cover_faces={i: faces for i, (_, faces, _) in made.covers.items()},
            cover_flat={i: flat for i, (_, _, flat) in made.covers.items()},
            support=top,
        ),
    )
    job.save("poses", _poses(clip, made, weight, want))
    job.note(**notes, **more, **made.notes, wall_m=round(ahead, 3))


@dataclasses.dataclass
class _Weight:
    """The hanging thing, found by its outline."""

    name: str
    form: Any
    poses: dict[int, tuple[np.ndarray, np.ndarray]]
    middle: np.ndarray  # centre of mass in the form's axes
    volume: float
    inertia: np.ndarray
    coat: tuple[float, float]
    still: tuple[np.ndarray, np.ndarray]  # its pose in the still picture
    touch: tuple[np.ndarray, np.ndarray] | None  # and at the first touch
    notes: dict[str, Any]

    @property
    def spot(self) -> np.ndarray:
        """(x, y) m, where it comes down."""
        return self.poses[max(self.poses)][0][:2]


class _Made:
    """What goes into the assets, collected."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.items, self.places, self.notes = folder, [], {}, {}
        self.nodes, self.cells, self.follow, self.shares, self.covers = {}, {}, {}, {}, {}
        self.behind = -np.inf  # m, world y: where the pillows end

    def write(self, name: str, groups: dict[str, mesh.Mesh]) -> np.ndarray:
        from .skin import write

        return write(self.folder / f"{name}.obj", groups)

    def pieces(self, name: str, parts: list[mesh.Mesh]) -> list[Shape]:
        for k, part in enumerate(parts):
            mesh.write_obj(self.folder / f"{name}_{k}.obj", part)
        return [Shape("convex", mesh=f"{name}_{k}.obj") for k in range(len(parts))]


def _things(objects: list[dict] | None) -> dict[str, dict]:
    things = {o["id"]: o for o in objects or []}
    if not any("sewn" in o for o in things.values()):
        raise Refused(
            "no_pillow", "no object says how it is sewn: `sewn = { panel = [across, deep], piping = [[x, y], ...] }`"
        )
    return things


def _row(masks: Masks, frame: int) -> int:
    row = np.flatnonzero(masks.frames == frame)
    if not len(row):
        raise Refused("no_mask", f"frame {frame} has no masks")
    return int(row[0])


def _top(shown: dict[str, np.ndarray], things: dict[str, dict]) -> int:
    """The highest row of the picture in which a pillow lies."""
    return min(int(np.flatnonzero(shown[i].any(1))[0]) for i, o in things.items() if "sewn" in o)


def _weigh(clip: Clip, masks: Masks, camera: Camera, things: dict[str, dict], want: dict[str, Any]) -> _Weight | None:
    from . import kettlebell as kb

    names = [i for i, o in things.items() if o["role"] == "dynamic" and "sewn" not in o]
    if not names:
        return None
    name = names[0]
    outlines = {f: kb.seen(clip, masks, name, f, want["readout_s"]) for f in want["weight_frames"]}
    known = _width(things[name])
    width = known or 0.15
    tried = [kb.fit(camera, outlines, width, turn) for turn in (-0.3, 0.3)]
    form, poses, notes = min(tried, key=lambda t: np.mean(list(t[2]["outline_px_median"].values())))
    if (off := np.mean(list(notes["outline_px_median"].values()))) > 1.0:
        raise Refused(
            "no_kettlebell", f"no body of revolution with a handle fits the outline of {name}: {off:.1f} px off"
        )
    mass = things[name].get("mass_kg")
    notes = {"weight_outline_px": notes["outline_px_median"], "weight_kg_if_iron": round(kb.weigh(form), 2)}
    if mass:
        notes["weight_width_m_by_its_mass"] = round(kb.sized(form, mass), 4)
        if not known:
            larger = notes["weight_width_m_by_its_mass"] / width
            form = form.scaled(larger)
            poses = {f: (camera.T()[:3, 3] + (p - camera.T()[:3, 3]) * larger, q) for f, (p, q) in poses.items()}
    volume, middle, inertia = kb.volume(form)
    last = max(poses)
    coat = kb.coated(form, poses[last], camera, clip.read(last, last + 1)[0])
    outline = kb.seen(clip, masks, name, want["frame"], 0.0)  # nothing moves there
    still = kb.follow(camera, form, outline, kb.placed(camera, outline, form, poses[min(poses)][1]))
    touch = None
    if want["touch_frame"] is not None:
        around = int(np.floor(want["touch_frame"])), int(np.ceil(want["touch_frame"]))
        near = {
            f: kb.follow(camera, form, kb.seen(clip, masks, name, f, want["readout_s"]), poses[last]) for f in around
        }
        share = want["touch_frame"] - around[0]
        a, b = near[around[0]], near[around[1]]
        touch = a[0] + share * (b[0] - a[0]), geom.slerp(a[1], b[1], share)
    return _Weight(name, form, poses, middle, volume, inertia, coat, still, touch, notes)


def _width(o: dict) -> float | None:
    """m, as the recipe has it: in its own words, or as the other modules read the size of a round thing."""
    return o.get("width_m") or next(iter(o.get("size_m") or []), None)


def _scaled(
    camera: Camera, far: np.ndarray, shown: dict[str, np.ndarray], weight: _Weight | None, want: dict[str, Any]
) -> tuple[Camera, np.ndarray, dict]:
    """The camera in metres and the point map in the world, m."""
    import cv2

    from . import depth

    h, w = far.shape
    inner = lambda m: (
        cv2.erode(
            (cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8),
            np.ones((3, 3), np.uint8),
        )
        > 0
    )
    if weight is None:
        if not camera.metric:
            raise Refused("no_length", "neither the camera nor a thing says how long anything is")
        return camera, geom.transform(camera.T(), depth.in_camera(far, camera)), {}
    thing = inner(shown[weight.name])
    near_side = _median_depth(camera, weight, thing)
    if not camera.metric:
        factor = near_side / float(np.median(far[thing]))
        T = camera.T_world_cam.copy()
        T[:3, 3] *= factor
        # the weight was placed in a world whose camera stood elsewhere: it stays where it is seen
        moved = T[:3, 3] - camera.T()[:3, 3]
        weight.poses = {f: (p + moved, q) for f, (p, q) in weight.poses.items()}
        if weight.touch:
            weight.touch = weight.touch[0] + moved, weight.touch[1]
        camera = dataclasses.replace(camera, T_world_cam=T, metric=True, scale_anchor="known_size", scale_sigma=0.02)
    bare = _bare_table(camera, shown, want, (h, w))
    if bare is None:
        return (
            camera,
            geom.transform(camera.T(), depth.in_camera(far, camera)),
            {"point_map": "as it is: no table edge was given"},
        )
    points, notes = depth.settled(far, camera, bare, thing, near_side)
    return camera, points, {"point_map": {k: round(v, 4) for k, v in notes.items()}}


def _median_depth(camera: Camera, weight: _Weight, thing: np.ndarray) -> float:
    """m along the camera's axis: the middle value of what the picture shows of the weight, as drawn at its place there."""
    import cv2

    from . import kettlebell as kb
    from . import raster

    parts, _ = kb.meshes(weight.form, weight.coat)
    depths = []
    for part in parts.values():
        placed = part.vertices @ geom.quat_to_mat(weight.still[1]).T + weight.still[0]
        depths.append(raster.look(placed, part.faces, camera).depth)
    drawn = cv2.resize(np.min(depths, 0).astype(np.float32), thing.shape[::-1], interpolation=cv2.INTER_NEAREST)
    both = thing & np.isfinite(drawn)
    if both.sum() < 20:
        raise Refused("weight_not_there", f"{weight.name} is not where its outline has it in the still picture")
    return float(np.median(drawn[both]))


def _bare_table(
    camera: Camera, shown: dict[str, np.ndarray], want: dict[str, Any], raster: tuple[int, int]
) -> np.ndarray | None:
    """(h, w) bool: a strip of the table just behind its front edge, where nothing lies."""
    if not want["table"]:
        return None
    (x0, y0), (x1, y1) = want["table"]["front"]
    h, w = raster
    u, v = (np.arange(w) + 0.5) * camera.size[0] / w, (np.arange(h) + 0.5) * camera.size[1] / h
    edge = y0 + (u - x0) * (y1 - y0) / (x1 - x0)
    high = camera.size[1] / 720
    strip = (
        (v[:, None] < edge - 5 * high)
        & (v[:, None] > edge - 28 * high)
        & (u > max(min(x0, x1), 0) + 60 * high)
        & (u < max(x0, x1) - 10)
    )
    rows, columns = np.minimum(v.astype(int), camera.size[1] - 1), np.minimum(u.astype(int), camera.size[0] - 1)
    return strip & ~np.any(list(shown.values()), 0)[np.ix_(rows, columns)]


def _pillows(
    clip: Clip,
    camera: Camera,
    things: dict[str, dict],
    shown: dict[str, np.ndarray],
    points: np.ndarray,
    weight: _Weight | None,
    want: dict[str, Any],
) -> tuple[dict, dict]:
    from . import pillow, piping

    sewn = {i: o["sewn"] for i, o in things.items() if "sewn" in o}
    frame = clip.first_frame + want["frame"]
    picture = media.read_video(clip.video, None, frame, frame + 1)[0]  # at its full size: the cord is a few pixels wide
    fine = picture.shape[1] / clip.size[0]
    lines, touched, beside = {}, {}, {}
    for i, s in sewn.items():
        width = s.get("cord_m", 0.004) * camera.K[0, 0] / 0.65 * fine
        lines[i] = piping.follow(picture, (np.asarray(s["piping"], float) * fine).tolist(), max(width, 3.0)) / fine
    if weight and weight.touch:
        from . import kettlebell as kb

        body = kb.foot(weight.form)
        placed = body.vertices @ geom.quat_to_mat(weight.touch[1]).T + weight.touch[0]
        low = placed[placed[:, 2].argmin()]
        pixel = camera.project(low[None])[0][0]
        under = min(sewn, key=lambda i: _off(shown[i], pixel))
        touched, beside = {under: low}, {under: [(placed, body.faces)]}
    cuts = {i: pillow.Cut(tuple(s["panel"]), s.get("gathered", 0.0)) for i, s in sewn.items()}
    masks = {i: shown[i] for i in sewn}
    lower = {i: (weight.spot, s["lower_m"]) for i, s in sewn.items() if weight and s.get("lower_m")}
    found = pillow.close(camera, cuts, masks, lines, points, touched, beside, lower)
    return found, {"touched_m": {i: [round(float(x), 4) for x in p] for i, p in touched.items()}}


def _off(mask: np.ndarray, pixel: np.ndarray) -> float:
    """Columns between a pixel and a mask."""
    columns = np.flatnonzero(mask.any(0))
    return float(np.abs(columns - pixel[0]).min())


def _add_pillows(
    made: _Made, camera: Camera, pillows: dict, things: dict[str, dict], weight: _Weight | None, want: dict[str, Any]
) -> None:
    from . import cover, ears, pillow, room, skin

    spot = weight.spot if weight else None
    covers, drawn = {}, {}
    for i, bent in pillows.items():
        soft = things[i]["role"] == "dynamic"
        covers[i] = cover.laid(bent, camera, want["cloth_m"] if soft else None)
        lines = pillow.lines_for(covers[i], spot if soft else None)
        covers[i] = cover.uncrossed(covers[i], *lines)
        if soft:  # an engine has to start from it, and its yarns push back
            covers[i] = ears.uncrushed(covers[i], bent.planes, lines)
        drawn[i] = cover.hung(covers[i], *lines)
    leaning = None
    for i in sorted(pillows, key=lambda i: things[i]["role"] != "dynamic"):  # the soft ones first: the others make room
        bent, shape, o = pillows[i], drawn[i].shape, things[i]
        others = [(d.shape.vertices, d.shape.faces) for k, d in drawn.items() if k != i]
        cloth, cord, sheet = skin.skin(shape, camera, others, o["sewn"].get("cord_m", 0.004), drawn[i].cord)
        stretch = covers[i].stretch()[:, 0]
        notes = {
            "frame0_px": pillow.misses(shape, camera, bent.see),
            "stretch_pct": [round(100 * float(np.quantile(stretch, q)), 2) for q in (0.5, 0.95)],
            "least_area": round(float(ears.shares(covers[i]).min()), 2),  # of a triangle over its cut
        }
        usual = {"surface": o.get("surface", "")}
        if o["role"] == "dynamic" and _soft(o).cover == "loose":
            made.follow[i], made.shares[i], hanging = drawn[i].ties(cord.vertices)
            cord = dataclasses.replace(cord, vertices=hanging)
        if o["role"] == "dynamic":
            middle, notes["body"] = _soft_body(made, i, o, bent, covers[i], cloth, cord, spot, want)
            volume = float(mesh.sizes(made.nodes[i], made.cells[i]).sum())
            soft = _soft(o)
            made.items.append(
                Asset(i, o["role"], [], f"{i}.obj", volume, [1.0] * 3, soft=soft, method="sewn cushion", **usual)
            )
            leaning = mesh.Mesh(
                np.concatenate([cloth.vertices, cord.vertices]),
                np.concatenate([cloth.faces, cord.faces + len(cloth.vertices)]),
            )
        else:
            volume, middle, inertia = mesh.solid(mesh.Mesh(shape.vertices, shape.faces))
            moments, quat = (x.tolist() for x in mesh.principal(inertia))
            pieces = (
                room.slabs(shape, leaning, (bent.planes[0][0], -bent.planes[0][1]))
                if leaning and bent.planes
                else [mesh.hull(shape.vertices)]
            )
            if leaning:
                notes["air_mm"] = round(1e3 * room.air_between(leaning.vertices, pieces), 2)
            shapes, method = made.pieces(i, [p.moved(-middle) for p in pieces]), "sewn cushion, stiff"
            made.items.append(
                Asset(i, o["role"], shapes, f"{i}.obj", float(volume), moments, quat, method=method, **usual)
            )
        made.write(i, {"cloth": cloth.moved(-middle), "piping": cord.moved(-middle)})
        made.behind = max(made.behind, float(cloth.vertices[:, 1].max()), float(cord.vertices[:, 1].max()))
        (made.folder / f"{i}_sheet.json").write_text(json.dumps(sheet.picture()) + "\n")
        _panels(made.folder / f"{i}_panels.npz", covers[i], shape, middle)
        made.places[i], made.notes[i] = middle, notes


def _soft(o: dict) -> Soft:
    s = o["sewn"]
    loose = s.get("cover", "loose") == "loose"
    more = {"cover": "loose", "gathered": s.get("gathered", 0.0)} if loose else {}
    return Soft("solid", s.get("cover_m", 0.0003), o.get("material", ""), **more)


def _soft_body(
    made: _Made,
    i: str,
    o: dict,
    bent: Any,
    cloth: Any,
    skin: mesh.Mesh,
    cord: mesh.Mesh,
    spot: Any,
    want: dict,
) -> tuple[np.ndarray, dict[str, Any]]:
    """The filling, the cover on it and what the drawn vertices hang on. Returns the centre of mass, the origin of the asset frame."""
    from . import body
    from .bend import halved, regrid

    loose = _soft(o).cover == "loose"
    if loose:
        nodes, cells, notes = _filling(
            cloth.vertices, cloth.faces, cloth.cut, spot, want["nodes"], want["edge_cells"], bent.planes
        )
    else:  # the cover is the skin of the body: that lies on the cloth as it is drawn
        around = regrid(cloth, halved(halved(cloth.a)), halved(halved(cloth.b)))
        around.vertices[:, 2] = np.maximum(around.vertices[:, 2], 0)
        fine, ridge = _finer(spot), around.vertices[around.seam]
        nodes, cells = body.fill(
            around.vertices, around.faces, want["nodes"], fine=fine, ridge=ridge, planes=bent.planes
        )
        notes = {"nodes": len(nodes), "worst_quality": round(float(body.quality(nodes, cells).min()), 2)}
    middle = mesh.middle(nodes, cells)
    made.nodes[i], made.cells[i] = nodes - middle, cells
    if loose:
        made.covers[i] = cloth.vertices - middle, cloth.faces, cloth.cut
    else:
        made.follow[i], made.shares[i] = mesh.hang(np.concatenate([skin.vertices, cord.vertices]), nodes)
    return middle, notes


def _finer(spot: Any) -> list:
    """Cells half as long where a weight comes down."""
    return [] if spot is None else [(tuple(map(float, spot)), 0.10, 0.5)]


def _filling(
    cover: np.ndarray, faces: np.ndarray, flat: np.ndarray, spot: Any, count: int, edge_cells: Any, planes: list = ()
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Nodes and cells inside of a loose cover that lies on the table z = 0: the first of three tries in which nothing goes through the
    cover and no cell is flat, or the best one."""
    from . import body

    seam = mesh.seam(faces, flat)
    deep = _cells_beside(flat[seam], edge_cells)
    usual = {"radius": 0.003, "lip": 0.35, "within": AIR, "fine": _finer(spot), "ridge": cover[seam], "planes": planes}
    tried = []
    for seed in range(3):
        nodes, cells = body.fill(cover, faces, count, seed=seed, deep=deep, **usual)
        worst = float(body.quality(nodes, cells).min())
        tried.append((body.through(nodes, cells, cover, faces), max(0.25 - worst, 0), seed, nodes, cells))
        if not any(tried[-1][:2]):
            break
    through, _, _, nodes, cells = min(tried, key=lambda t: t[:3])
    return nodes, cells, {
        "nodes": len(nodes),
        "worst_quality": round(float(body.quality(nodes, cells).min()), 2),
        "on_table": int((np.abs(nodes[:, 2] - AIR) < 1e-6).sum()),
        "through_the_cover": through,
    }  # fmt: skip


def _cells_beside(seam: np.ndarray, edge_cells: Any) -> np.ndarray | None:
    """How many cells are wanted through the thickness beside each place (S, 2) m of the seam on the flat panels: one number, or one per
    side."""
    if not edge_cells:
        return None
    if not isinstance(edge_cells, dict):
        return np.full(len(seam), float(edge_cells))
    a, b = (seam / np.abs(seam).max(0)).T
    sides = {"front": b < -1 + 1e-6, "right": a > 1 - 1e-6, "back": b > 1 - 1e-6, "left": a < -1 + 1e-6}
    if odd := set(edge_cells) - set(sides):
        raise Refused("no_such_side", f"a pillow has the sides {', '.join(sides)}, not {', '.join(sorted(odd))}")
    found = np.zeros(len(seam))
    for side, count in edge_cells.items():
        found[sides[side]] = np.maximum(found[sides[side]], count)
    return found


def _panels(path: Path, shape: Any, drawn: Any, middle: np.ndarray) -> None:
    """The cloth as cut, for whoever cuts it finer: places on the flat panels in m, for the cover and for the drawn mesh, whose cloth
    vertices come first in its OBJ. Along the seam an edge is (1 - gathered) times as long as it is flat."""
    np.savez_compressed(
        path, size=shape.size, gathered=shape.gathered, vertices=shape.vertices - middle, faces=shape.faces, side=shape.flat[:, 0].astype(np.int8), flat=shape.cut, seam=shape.seam,
        drawn_faces=drawn.faces, drawn_side=drawn.flat[:, 0].astype(np.int8), drawn_flat=drawn.cut, drawn_seam=drawn.seam,
    )  # fmt: skip


def _add_weight(made: _Made, weight: _Weight, things: dict[str, dict]) -> None:
    from . import kettlebell as kb
    from . import room

    parts, pieces = kb.meshes(weight.form, weight.coat)
    made.write(weight.name, {k: p.moved(-weight.middle) for k, p in parts.items()})
    moments, quat = mesh.principal(weight.inertia)
    shapes = made.pieces(weight.name, [p.moved(-weight.middle) for p in pieces])
    surface = things[weight.name].get("surface", "")
    made.items.append(
        Asset(
            weight.name,
            "dynamic",
            shapes,
            f"{weight.name}.obj",
            weight.volume,
            moments.tolist(),
            quat.tolist(),
            surface=surface,
            method="outline: body of revolution, swept handle",
        )
    )
    made.notes |= weight.notes
    for i, o in things.items():
        if "strap" in o:
            bar = float(weight.form.radius[len(weight.form.radius) // 2])
            made.write(i, {"strap": room.strap(o["strap"]["width_m"], bar, o["strap"].get("long_m", 1.0))})
            made.items.append(
                Asset(
                    i,
                    "drawn",
                    [],
                    f"{i}.obj",
                    0.0,
                    [0.0] * 3,
                    surface=o.get("surface", ""),
                    method="width as given, around the bar",
                )
            )


def _poses(clip: Clip, made: _Made, weight: _Weight | None, want: dict[str, Any]) -> Poses:
    """Where things are before anything touches them: the pillows until then, the weight in the frames in which its shape was found."""
    count = len(clip)
    until = np.arange(count) <= (want["frame"] if want["touch_frame"] is None else int(np.floor(want["touch_frame"])))
    out = Poses(np.arange(count), clip.t, metric=True, readout_s=want["readout_s"] or None)

    def add(name: str, rows: np.ndarray, pos: np.ndarray, quat: np.ndarray, sigma: np.ndarray) -> None:
        out.pos[name], out.quat[name] = np.full((count, 3), np.nan), np.full((count, 4), np.nan)
        out.info[name], out.state[name] = np.zeros((count, 6, 6)), np.ones(count, int)
        out.pos[name][rows], out.quat[name][rows] = pos, quat
        out.info[name][rows], out.state[name][rows] = np.diag(1 / sigma**2), 0

    for i, middle in made.places.items():
        add(i, until, middle, np.array([1.0, 0, 0, 0]), UNCERTAIN)
    if weight:
        frames = sorted(weight.poses)
        turns = np.array([weight.poses[f][1] for f in frames])
        places = np.array([weight.poses[f][0] + geom.quat_to_mat(weight.poses[f][1]) @ weight.middle for f in frames])
        add(
            weight.name,
            np.isin(np.arange(count), frames),
            places,
            turns,
            np.array([1e-3, 5e-3, 1e-3, 0.02, 0.02, 0.06]),
        )
    return out


@module(
    "softshape.fill",
    inputs={"assets": Assets},
    outputs={"assets": Assets},
    params={
        "nodes": 3600,  # of the filling, before its edge is cut finer
        "edge_cells": None,  # at least so many cells through its thickness, near the seam too: 4, or {front = 4, left = 4}
        "spot": None,  # (x, y) m from the thing's origin: where a weight comes down, and the cells are half as long
    },
    runtime=Runtime(where="modal", cpu=1, memory_gb=4, timeout_s=900),
)
def fill(job: Job) -> None:
    """Cuts the filling of every soft thing with a loose cover anew. All else stays, the origin too, so that its poses still hold."""
    assets, want, made = job.load("assets"), job.params, {}
    loose = [a.id for a in assets.items if a.soft and a.soft.cover == "loose" and a.id in assets.cover_flat]
    if not loose:
        raise Refused("no_loose_cover", "no soft thing has a cover of its own with its flat places")
    for i in loose:
        cover = assets.cover_nodes[i]
        table = np.array([0, 0, cover[:, 2].min()])
        nodes, cells, notes = _filling(
            cover - table, assets.cover_faces[i], assets.cover_flat[i], want["spot"], want["nodes"], want["edge_cells"]
        )
        made[i] = nodes + table, cells
        job.note(**{i: notes})
    items = [
        dataclasses.replace(a, volume=float(mesh.sizes(*made[a.id]).sum())) if a.id in made else a for a in assets.items
    ]
    nodes, cells = ({**old, **{i: m[k] for i, m in made.items()}} for k, old in enumerate((assets.nodes, assets.cells)))
    job.save("assets", dataclasses.replace(assets, items=items, nodes=nodes, cells=cells))
