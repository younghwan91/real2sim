"""One recording through `scene.build` and an engine: from the first moments of a take to the path of its body.

`scene.build` gets what it gets from a clip: a clock, the shapes, measured poses and the time to start from. What it cannot be
told yet is done here:

- which side of which body another one lies on, unless it is the table: `rested`;
- when a body was let go: `slide` and `fall` find it, and it becomes `t0`;
- that a body in the air falls with g: the four samples before the impact are too few for `scene.build`;
- how a motor moved a part when it did not turn evenly: the measured series is put into the scene.

A rollout begins when the body is let go. Before that it is where it was held.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from ..contract import Asset, Camera, Poses, Rollout, Scene, call, geom, mesh
from .data import FPS, Event, Take, mean

SIGMA = [5e-5] * 3 + [1e-3] * 3  # m and rad of one pose
WINDOW = 7  # samples: 0.2 s, as long as `scene.build` looks
HELD = 1e-3  # m, a body that moves less than this in the window was not let go in it
DIGITS = 9  # of the numbers for an engine, see `snapped`


@dataclasses.dataclass
class First:
    """What a take says about its start."""

    t0: float  # s, when the body is let go; 0 when it moves already
    take: Take  # the poses that `scene.build` may see
    linvel: np.ndarray | None = None  # m/s and rad/s, only where `scene.build` cannot find them
    angvel: np.ndarray | None = None


def published(event: Event) -> First:
    """The paper's start: at rest where the body is on average in the first sample. A motor moves its part as it did on average."""
    rows = event.frames
    take = Take(
        *({i: np.repeat(x, rows, 0) for i, x in table.items()} for table in (event.start.pos, event.start.quat))
    )
    if event.driven:
        motor = mean(event.trials, event)
        take.pos[event.part], take.quat[event.part] = motor.pos[event.part][:rows], motor.quat[event.part][:rows]
    return First(0.0, whole(event, take))


def measured(event: Event, take: Take) -> First:
    """The start of a recording, or of the mean of several, from its first samples."""
    if event.falls:
        return fall(event, take)
    take = whole(event, take)
    if event.driven:
        return First(0.0, take)
    rows = min(WINDOW, untouched(event, take, 0.0))
    take = Take(*({i: x[:rows] for i, x in table.items()} for table in (take.pos, take.quat)))
    return First(slide(take.pos[event.body]), take)


def whole(event: Event, take: Take) -> Take:
    """A recording with a place for every body: what nobody recorded stands where the metadata say."""
    made = Take(dict(take.pos), dict(take.quat))
    if event.part and event.part not in made.pos:
        made.pos[event.part] = np.repeat(event.start.pos[event.part], len(take), 0)
        made.quat[event.part] = np.repeat(event.start.quat[event.part], len(take), 0)
    return made if event.falls else rested(event, made)


def scene(event: Event, first: First, folder: Path) -> Scene:
    from ..scene.modules import build

    rows = np.arange(min(event.frames, len(first.take)))
    shown = dict(first.take.pos), dict(first.take.quat)
    if event.driven:  # `scene.build` sees it stand still
        shown = tuple(t | {event.part: np.repeat(t[event.part][:1], len(rows), 0)} for t in shown)
    inputs = {
        "camera": camera(event.frames).save(folder / "in" / "camera"),
        "assets": folder / "in" / "assets",
        "poses": poses(Take(*shown), rows).save(folder / "in" / "poses"),
    }
    if not inputs["assets"].exists():
        event.assets.save(inputs["assets"])
    params = {"t0": float(snapped(first.t0))} | ({"driver_frames": [0, 4]} if event.driven else {})
    call(build, inputs, folder, params)
    made = Scene.load(folder / "scene")
    if event.driven:
        clock = made.driver_t[event.part]
        pos, quat = poses(first.take, np.arange(len(first.take))).at(event.part, clock)
        made = dataclasses.replace(made, driver_pos={event.part: pos}, driver_quat={event.part: quat})
    if first.linvel is not None:
        made = dataclasses.replace(made, linvel0={event.body: first.linvel}, angvel0={event.body: first.angvel})
    numbers = "pos0", "quat0", "linvel0", "angvel0", "driver_pos", "driver_quat"
    return dataclasses.replace(made, **{n: {i: snapped(x) for i, x in getattr(made, n).items()} for n in numbers})


def snapped(x: np.ndarray | float) -> np.ndarray:
    """To the next multiple of 2^-30, a nanometre. The last digit that numpy finds depends on the kind of computer, and an
    engine can make centimetres of it: one that let a cube hop on a tilting board did. Not to a round decimal: the recordings
    are decimals, and what lies half way between two would again go either way."""
    return np.round(np.asarray(x) * 2.0**30) / 2.0**30 + 0.0  # and no -0


def path(event: Event, rollout: Rollout) -> np.ndarray:
    """(F, D) of the point that the paper scores, at the times of the samples; until the rollout begins, the body is held."""
    return event.path(*rollout.at(event.body, np.maximum(np.arange(event.frames) / FPS, rollout.t[0])))


# --- what the first samples say ----------------------------------------------------------------------


def slide(path: np.ndarray) -> float:
    """When the body begins to move, at a constant acceleration from rest; 0 when it began before the recording."""
    if np.linalg.norm(path[-1] - path[0]) < HELD:
        return 0.0
    t = np.arange(len(path)) / FPS

    def misfit(begin: float) -> float:
        shape = np.stack([np.ones(len(t)), np.maximum(t - begin, 0) ** 2], -1)
        return float(((shape @ np.linalg.lstsq(shape, path, rcond=None)[0] - path) ** 2).sum())

    return max(0.0, _least(misfit, -0.3, t[-3]))


def fall(event: Event, take: Take) -> First:
    """A body let go in the air. A hand or gripper opens slowly: for two or three samples it still brakes the fall. The later
    ones, up to the first contact, lie on a parabola with g, and the start is where and when that one begins at rest."""
    body, pos, quat = event.body, take.pos[event.body], take.quat[event.body]
    floor = 0.0
    if event.part:
        floor = (_points(event, event.part) @ geom.quat_to_mat(event.start.quat[event.part][0])[2]).max()
        floor += event.start.pos[event.part][0][2]
    last = untouched(event, take, floor)
    braked = np.abs(np.diff(pos[:last, 2], 2) * FPS**2 + geom.GRAVITY) > 0.2 * geom.GRAVITY
    free = slice(min(last - 2, int(np.flatnonzero(braked).max(initial=-1)) + 1), last)
    t = np.arange(last)[free] / FPS
    turned = geom.quat_to_rotvec(geom.quat_mul(quat[free], geom.quat_conj(quat[0])))
    level = pos[free] + [0, 0, geom.GRAVITY / 2] * t[:, None] ** 2
    shape = np.stack([np.ones(len(t)), t], -1)
    at, speed = np.linalg.lstsq(shape, np.concatenate([level, turned], -1), rcond=None)[0]
    t0 = max(0.0, speed[2] / geom.GRAVITY)
    place = at[:3] + speed[:3] * t0 - [0, 0, geom.GRAVITY / 2 * t0**2]
    turn = geom.quat_mul(geom.rotvec_to_quat(at[3:] + speed[3:] * t0), quat[0])
    held = whole(event, Take({body: np.repeat(place[None], WINDOW, 0)}, {body: np.repeat(turn[None], WINDOW, 0)}))
    return First(t0, held, speed[:3] - [0, 0, geom.GRAVITY * t0], speed[3:])


def untouched(event: Event, take: Take, floor: float) -> int:
    """How many samples pass before the body can touch what lies at the height `floor`: going on as before and with g, its
    lowest point would be below it at the next one."""
    points, pos, quat = _points(event, event.body), take.pos[event.body], take.quat[event.body]
    low = (points @ np.swapaxes(geom.quat_to_mat(quat), 1, 2))[..., 2].min(1) + pos[:, 2]
    then = low[1:-1] + np.diff(low)[:-1] - geom.GRAVITY / FPS**2
    return 2 + int(np.argmax(then < floor)) if (then < floor).any() else len(pos)


def rested(event: Event, take: Take) -> Take:
    """The body turned flat onto its part, and the part moved along the normal of their contact until they just touch.

    The markers know neither: they are glued somewhere. Both corrections are constant in the frame of what they move.
    """
    body, part = event.body, event.part
    made = Take(dict(take.pos), dict(take.quat))
    now = made.quat[body][0]
    flat = event.start.quat[body][0]
    if body == "cube":
        flat = _laid(now, geom.quat_to_mat(made.quat[part][0])[:, 2])
    made.quat[body] = geom.quat_mul(made.quat[body], geom.quat_mul(geom.quat_conj(now), flat))
    rows = slice(0, 5)
    turn = geom.quat_to_mat(made.quat[part])
    apart = np.einsum("nji,nj->ni", turn[rows], (made.pos[body] - made.pos[part])[rows]).mean(0)  # in the part's frame
    relative = turn[0].T @ geom.quat_to_mat(flat)
    mine, its = _points(event, body) @ relative.T + apart, _points(event, part)
    normals = _normals(its)
    gaps = (mine @ normals.T).min(0) - (its @ normals.T).max(0)
    k = gaps.argmax()  # the direction in which the two overlap least
    made.pos[part] = made.pos[part] + turn @ (gaps[k] * normals[k])
    return made


def _laid(quat: np.ndarray, up: np.ndarray) -> np.ndarray:
    """A cube turned the short way until one of its sides faces `up`."""
    axes = geom.quat_to_mat(quat)
    k = np.abs(up @ axes).argmax()
    side = axes[:, k] * np.sign(up @ axes[:, k])
    axis = np.cross(side, up)
    length = np.linalg.norm(axis)
    turn = axis / max(length, 1e-12) * np.arctan2(length, side @ up)
    return geom.quat_mul(geom.rotvec_to_quat(turn), quat)


def _least(misfit, low: float, high: float) -> float:
    """The place of the smallest value of a function of one number, to 0.1 ms."""
    while high - low > 1e-4:
        x = np.linspace(low, high, 25)
        k = int(np.argmin([misfit(v) for v in x]))
        low, high = x[max(k - 1, 0)], x[min(k + 1, len(x) - 1)]
    return float((low + high) / 2)


# --- shapes and artifacts ------------------------------------------------------------------------------


def _points(event: Event, body: str) -> np.ndarray:
    """Vertices in the frame of the asset."""
    asset: Asset = event.assets.get(body)
    return mesh.read_obj(Path(event.assets.meshes) / asset.visual).vertices


def _normals(points: np.ndarray) -> np.ndarray:
    corners = (made := mesh.hull(points)).vertices[made.faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def camera(frames: int) -> Camera:
    """There is none. `scene.build` wants one for its clock and to know that lengths are metres."""
    K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
    place = geom.look_at(np.array([0.3, -1.0, 0.4]), np.array([0.3, 0.4, 0.15]))
    t = np.arange(frames) / FPS
    return Camera(K=K, T_world_cam=place, t=t, metric=True, scale_sigma=0.001, scale_anchor="marker")


def poses(take: Take, rows: np.ndarray) -> Poses:
    n = len(rows)
    info = np.tile(np.diag(1 / np.square(SIGMA)), (n, 1, 1))
    return Poses(
        frames=rows,
        t=rows / FPS,
        pos={i: p[rows] for i, p in take.pos.items()},
        quat={i: q[rows] for i, q in take.quat.items()},
        info=dict.fromkeys(take.pos, info),
        state=dict.fromkeys(take.pos, np.zeros(n, int)),
        metric=True,
    )
