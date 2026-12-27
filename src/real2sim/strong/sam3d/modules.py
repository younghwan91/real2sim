"""`strong.sam3d.whole`: one thing as a closed body, back included, from one picture and its mask.

SAM 3D Objects imagines the body (`model.py`), its hollow walls become a solid (`solid.py`), and the solid is put into our
camera until its outline lies on the mask (`place.py`). What the picture does not show is a guess of the model. Two cameras
that it never saw judged that guess on the first soft clip. A kettlebell came out well: its outline was off by 1.3 and 0.7 px
in the median, that of a body of revolution measured by hand by 0.6 and 0.5; its volume is 16 % smaller than that one's. A
pillow did not: its back was 12 cm too short, which a shape made by knowing how pillows are sewn was not.

Licence: SAM License for the code and the weights, which are given out by hand (`strong/makers.py`).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ...contract import (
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
    geom,
    media,
    mesh,
    module,
)
from . import model, place
from .solid import solid

WIDE = 1920  # px; the picture that the model gets is at most this wide: it looks at 518 px around the thing
SURE = 0.1  # confidence below which a point of the camera's map is not used
FAR_OFF = 10.0  # px beside the seen outline beyond which a place counts no more when the tries are compared


@module(
    "strong.sam3d.whole",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera},
    outputs={"assets": Assets, "poses": Poses},
    params={
        "thing": None,  # its id in the masks
        "frame": 0,  # a sharp picture of it, with little in front of it
        "tries": 3,  # bodies the model makes; the one that fits the outline best before it is bent is kept
        # How far away it is: without this, by the camera's point map, which has to show the thing where it is in `frame`.
        # {px = [[x, y], [x, y]], m = 0.148}: two places of the picture at the sides of something round, and its diameter
        "known": None,
    },
    runtime=Runtime(where="modal", image="strong.sam3d", gpu="L40S", cpu=8, memory_gb=48, timeout_s=400),
    uses=("strong",),
)
def whole(job: Job) -> None:
    """The body's frame is parallel to the world's, with its centre of mass at the origin. `poses` has its place in `frame` and
    in no other. Its collision shape is one convex hull around it: the notes say how much larger that is."""
    clip, masks, camera = (job.load(name) for name in ("clip", "masks", "camera"))
    thing, frame, known = (job.params[name] for name in ("thing", "frame", "known"))
    own, others = _seen(masks, thing, frame)
    points = None if known else _points(camera)
    sight = place.sight(own, others, camera, points, frame)
    picture = _picture(clip, frame)
    fine = cv2.resize(own.astype(np.float32), picture.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0.5
    seeds = [job.seed + k for k in range(job.params["tries"])]
    best: tuple[float, mesh.Mesh, int] | None = None
    scores = {}
    for seed, made in zip(seeds, model.imagine(model.load(), picture, fine, points, seeds), strict=True):
        closed = solid(made.vertices, made.faces)
        body = mesh.Mesh(made.scale * closed.vertices @ made.turn.T + made.place, closed.faces)
        body = mesh.Mesh(place.fit(body, sight, camera, frame)(body.vertices), body.faces)
        off = np.abs(place.beside(place.draw(place.skin_of(body), camera, 2.0), sight.rim)[0])
        scores[seed] = round(float(np.minimum(off, FAR_OFF).mean()), 2)
        if best is None or scores[seed] < best[0]:
            best = scores[seed], body, seed
    _, body, seed = best
    if known:
        body = mesh.Mesh(body.vertices * place.farther(body, camera, known["px"], known["m"]), body.faces)
    bent = place.bend(body, sight, camera)
    off = np.abs(place.beside(place.draw(place.skin_of(bent), camera, 2.0), sight.rim)[0])
    world = mesh.Mesh(geom.transform(camera.T(frame), bent.vertices), bent.faces)
    share = _save(job, world, masks, clip, camera, thing, frame)
    job.note(
        px_beside_the_outline_of_each_try=scores,
        seed=seed,
        outline_px={"median": round(float(np.median(off)), 2), "p95": round(float(np.percentile(off, 95)), 2)},
        bent_by=round(float(np.percentile(np.linalg.norm(bent.vertices - body.vertices, axis=1), 95)), 4),
        stands=sight.stands,
        lowest=round(float(world.vertices[:, 2].min()), 4),
        box=np.round(np.ptp(world.vertices, axis=0), 4).tolist(),
        hull_over_volume=round(share, 3),
    )


def _seen(masks: Masks, thing: str | None, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """What the picture shows of the thing, and of all others."""
    if thing not in masks.ids():
        raise ValueError(f"strong.sam3d.whole needs `thing`: one of {', '.join(masks.ids())}, not {thing!r}")
    row = np.flatnonzero(masks.frames == frame)
    if not len(row) or not masks.mask(thing)[row[0]].any():
        raise Refused("no_mask", f"{thing} is not seen in frame {frame}")
    shown = {i: masks.mask(i)[row[0]] for i in masks.ids()}
    own = shown.pop(thing)
    return own, np.any([np.zeros_like(own), *shown.values()], 0)


def _points(camera: Camera) -> np.ndarray:
    if camera.points is None:
        raise Refused("no_depth", "the camera has no point map; say in `known` how wide something round is")
    with np.load(camera.points) as table:
        return np.where(table["confidence"][..., None] > SURE, table["xyz"], np.nan)


def _picture(clip: Clip, frame: int) -> np.ndarray:
    """Finer than the working grid, when the video is."""
    info = media.probe(clip.video)
    picture = clip.read(frame, frame + 1, size=(info["width"], info["height"]))[0]
    if info["width"] <= WIDE:
        return np.array(picture)
    return cv2.resize(picture, (WIDE, round(info["height"] * WIDE / info["width"])), interpolation=cv2.INTER_AREA)


def _save(job: Job, body: mesh.Mesh, masks: Masks, clip: Clip, camera: Camera, thing: str, frame: int) -> float:
    """Writes both artifacts. Returns how many times larger the hull is than the body."""
    volume, middle, inertia = mesh.solid(body)
    body = mesh.Mesh(body.vertices - middle, body.faces, _patches(len(body.faces)))
    around = mesh.hull(body.vertices)
    meshes = job.scratch / "meshes"
    meshes.mkdir()
    mesh.write_obj(meshes / f"{thing}.obj", body)
    mesh.write_obj(meshes / f"{thing}_hull.obj", around)
    moments, turn = mesh.principal(inertia)
    role = next(o.role for o in masks.objects if o.id == thing)
    shapes = [Shape("convex", mesh=f"{thing}_hull.obj")]
    asset = Asset(
        thing, role, shapes, f"{thing}.obj", volume, moments.tolist(), turn.tolist(), method="strong.sam3d.whole"
    )
    job.save("assets", Assets([asset], meshes, metric=camera.metric, size_sigma=0.1))
    count = len(clip)
    pos, quat, info = np.full((count, 3), np.nan), np.full((count, 4), np.nan), np.zeros((count, 6, 6))
    state = np.full(count, 3)  # lost: nobody looked
    # Across the view the outline holds it, along the view only the depth does; which way it is turned is half a guess.
    along = camera.T(frame)[:3, 2]
    spread = 0.003**2 * np.eye(3) + (0.05 * np.linalg.norm(middle - camera.T(frame)[:3, 3])) ** 2 * np.outer(
        along, along
    )
    pos[frame], quat[frame], state[frame] = middle, [1, 0, 0, 0], 0
    info[frame, :3, :3], info[frame, 3:, 3:] = np.linalg.inv(spread), np.eye(3) / np.radians(5) ** 2
    tables: dict[str, Any] = {"pos": pos, "quat": quat, "info": info, "state": state}
    job.save(
        "poses", Poses(np.arange(count), clip.t, **{k: {thing: v} for k, v in tables.items()}, metric=camera.metric)
    )
    return mesh.solid(around)[0] / volume


def _patches(count: int) -> np.ndarray:
    """(F, 3, 2) texture coordinates: a place of its own for each triangle, two to a square. Nothing is painted here."""
    side = int(np.ceil(np.sqrt((count + 1) // 2)))
    square = np.arange(count) // 2
    lower = np.array([[0.05, 0.05], [0.9, 0.05], [0.05, 0.9]])
    corners = np.where((np.arange(count) % 2 == 0)[:, None, None], lower, 1 - lower)
    return (np.stack([square % side, square // side], -1)[:, None] + corners) / side
