"""One least-squares fit of the camera, the sizes of all things and their places in some frames, to the edges that the frames show.

What one frame says about the place of one thing is eliminated at once, so that the equations stay as small as the camera and the sizes however many
frames there are. What lies on the table, or on another thing, touches it with its lowest places. Only a known length tells how large all of it is.

All edges of a thing may be seen a little too far out, or too far in, however many of them there are: light, blur and the file do that. So each
thing has a halo, one more unknown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ..contract import geom
from ..register.fit import LINE_SIGMA, moved, pose_rows, slopes
from ..track.outline import MASK_SIGMA, By, Film, Sight, look
from .first import Pose, Thing, Told, view
from .kinds import Body

STEP = np.array([1e-4, 1e-1, 1e-1, 1e-5, 1e-5, 1e-5])  # of the camera's numbers, for their slopes
FARTHEST = np.array([0.07, 30, 30, 0.05, 0.05, 0.07])  # one step may take the camera: edges are found only close by
TOUCH = 3e-4  # m, how well a thing at rest touches what it lies on
LEVEL = 0.07  # as a share of its size: places of a thing this little above its lowest one touch as well
HALO = 0.2  # px, sigma of what the outline of a thing is seen too large by on all sides
FAR_OFF = 2.0  # px, what a place of an outline counts at most, and when nothing is found there
TOGETHER = 5  # samples of an outline
LOOSE = 1 / np.repeat([1.0, 3.0], 3) ** 2  # 1/m^2, 1/rad^2: a direction that no edge shows stays as it is
HASTY = (
    1 / np.repeat([0.5, 6.0], 3) ** 2
)  # the same of m/s and rad/s, for a speed that the frames before and after tell


@dataclass
class Sighting:
    """A thing in a frame."""

    thing: str
    frame: int
    pose: Pose
    floor: float | None = None  # m, the height of the level place on which it lies; None: nobody says that it lies
    speed: np.ndarray | None = None  # (6,) m/s and rad/s, about; None: it lies still
    info: np.ndarray | None = None  # (6, 6) what the frame says when camera and sizes are right
    touch: np.ndarray = field(default_factory=lambda: np.zeros((6, 6)))  # and what lying at the height `floor` says
    seen: Sight | None = field(default=None, repr=False)


@dataclass
class Fitted:
    eye: np.ndarray  # (6,) see `first.view`
    bodies: dict[str, Body]
    halos: dict[str, float]  # px
    sightings: list[Sighting]
    covariance: np.ndarray  # of the six numbers of the camera and the logarithms of all sizes, in the order of `bodies`
    misfit: float  # px^2, robust mean over all samples of all outlines

    def sizes(self, thing: str) -> slice:
        at = 6
        for i, body in self.bodies.items():
            if i == thing:
                return slice(at, at + len(body.size))
            at += len(body.size)
        raise KeyError(thing)


def fit(
    film: Film,
    things: Sequence[Thing],
    told: Told,
    eye: np.ndarray,
    bodies: Mapping[str, Body],
    sightings: Sequence[Sighting],
    reach: Sequence[float] = (4.0, 2.5, 2.5),
    steps: int = 4,
    by: By = "both",
) -> Fitted:
    """From a state that is right within some px. `film.camera` is set to the camera of the moment and keeps the last one."""
    state = Fitted(
        eye.copy(), dict(bodies), dict.fromkeys(bodies, 0.0), [replace(s) for s in sightings], np.zeros((0, 0)), np.inf
    )
    for distance in reach:
        for _ in range(steps):
            H, g, back = _equations(film, things, told, state, distance, by)
            size = np.sqrt(np.diag(H))
            step = np.linalg.solve(H / size / size[:, None] + 1e-6 * np.eye(len(H)), g / size) / size
            step /= max(1.0, float(np.abs(step[:6] / FARTHEST).max()))
            _move(state, step, back)
    H, _, _ = _equations(film, things, told, state, reach[-1], by)
    state.covariance = np.linalg.inv(H)[: -len(bodies), : -len(bodies)]
    state.misfit = misfit(state.sightings)
    return state


def _equations(film: Film, things: Sequence[Thing], told: Told, state: Fitted, reach: float, by: By):
    """(information, pull) of camera and sizes with every place eliminated, and what gives the places back."""
    camera = film.camera = view(state.eye, film.clip.size, film.clip.t)
    halo = {i: 6 + sum(len(body.size) for body in state.bodies.values()) + k for k, i in enumerate(state.bodies)}
    count = max(halo.values()) + 1
    H, g, back = np.zeros((count, count)), np.zeros(count), []
    sure = told.sigma > 0
    H[range(6), range(6)] = np.where(sure, 1 / np.where(sure, told.sigma, 1) ** 2, 1e12)
    g[:6] = np.diag(H)[:6] * (told.eye - state.eye)
    for thing in things:
        at, (weights, expected) = state.sizes(thing.id), thing.belief()
        H[at, at] += weights.T @ weights
        g[at] += weights.T @ (expected - weights @ np.log(state.bodies[thing.id].size))
        H[halo[thing.id], halo[thing.id]] = 1 / HALO**2
        g[halo[thing.id]] = -state.halos[thing.id] / HALO**2
    if told.ruler:
        off = lambda e: np.log(told.ruler.reads(view(e, film.clip.size)) / told.ruler.m) / told.ruler.sigma
        slope = np.array([(off(state.eye + d) - off(state.eye - d)) / (2 * d.max()) for d in np.diag(STEP)])
        H[:6, :6] += np.outer(slope, slope)
        g[:6] -= slope * off(state.eye)
    by_camera = _by_camera(state.eye, film.clip.size)
    looks = {i: body.look() for i, body in state.bodies.items()}
    for s in state.sightings:
        body, (pos, quat), R = state.bodies[s.thing], s.pose, geom.quat_to_mat(s.pose[1])
        speed = np.zeros(6) if s.speed is None else s.speed
        s.seen = look(film, s.thing, looks[s.thing], s.frame, s.pose, speed, reach, by=by)
        lines, weight = s.seen.lines, s.seen.weight * ((LINE_SIGMA / MASK_SIGMA) ** 2 if by == "mask" else 1)
        world = lines.local @ R.T + pos
        rows = np.zeros((len(lines), count))
        rows[:, :6] = by_camera(world, lines.normal)
        across = slopes(camera, world, lines.normal) @ R if len(lines) else np.zeros((0, 3))
        rows[:, state.sizes(s.thing)] = np.einsum("nx,nxp->np", across, body.grows(lines.local)) * body.size
        rows[:, halo[s.thing]] = ~lines.crease
        own = pose_rows(camera, lines, pos, quat) if len(lines) else np.zeros((0, 6))
        pull = np.nan_to_num(s.seen.found.offset) - state.halos[s.thing] * ~lines.crease
        s.info = own.T @ (own * weight[:, None])
        if s.floor is not None:
            more, more_own, low, firm = touching(body, s.pose, s.floor, TOUCH)
            wide = np.zeros((len(low), count))
            wide[:, state.sizes(s.thing)] = more
            rows, own = np.concatenate([rows, wide]), np.concatenate([own, more_own])
            pull, weight = np.r_[pull, -low], np.r_[weight, firm]
            s.touch = more_own.T @ (more_own * firm[:, None])
        loose = LOOSE
        if s.speed is not None:  # a row is read the later the lower it is, and shows where the thing is by then
            late = np.pad(film.late(lines.pixel), (0, len(own) - len(lines)))
            own, loose = np.concatenate([own, own * late[:, None]], 1), np.r_[LOOSE, HASTY]
        pp = own.T @ (own * weight[:, None]) + np.diag(loose)
        cp, p = rows.T @ (own * weight[:, None]), own.T @ (weight * pull)
        solved = np.linalg.solve(pp, np.c_[cp.T, p])
        H += rows.T @ (rows * weight[:, None]) - cp @ solved[:, :-1]
        g += rows.T @ (weight * pull) - cp @ solved[:, -1]
        back.append(solved)
    return H, g, back


def _by_camera(eye: np.ndarray, size: tuple[int, int]):
    """How samples at places in the world move along their normals (N, 6) when the camera's numbers change."""
    near = [[view(eye + sign * d, size) for sign in (1, -1)] for d in np.diag(STEP)]

    def rows(world: np.ndarray, normal: np.ndarray) -> np.ndarray:
        change = [plus.project(world)[0] - minus.project(world)[0] for plus, minus in near]
        return np.stack([(c * normal).sum(1) / (2 * h) for c, h in zip(change, STEP)], -1)

    return rows


def touching(
    body: Body, pose: Pose, floor: float, sigma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The lowest places of a body that lies at the height `floor`: how their heights change with the logarithms of its sizes (K, P) and with
    its pose (K, 6), how far above `floor` they are, and the weight of each when the touch is known to `sigma` m."""
    points, radius = body.hull()
    R = geom.quat_to_mat(pose[1])
    arm = points @ R.T
    low = arm[:, 2] < arm[:, 2].min() + LEVEL * max(float(np.ptp(arm, axis=0).max()), 1e-9)
    points, arm = points[low], arm[low]
    grows = body.grows(points - radius * R[2]) if body.kind == "sphere" else body.grows(points)
    by_size = np.einsum("x,nxp->np", R[2], grows) * body.size
    by_pose = np.concatenate([np.tile([0.0, 0, 1], (len(arm), 1)), np.cross(arm, [0.0, 0, 1])], 1)
    high = pose[0][2] + arm[:, 2] - radius - floor
    return by_size, by_pose, high, np.full(len(arm), min(1.0, 4 / len(arm)) / sigma**2)


def _move(state: Fitted, step: np.ndarray, back: list[np.ndarray]) -> None:
    state.eye = state.eye + step[:6]
    for s, solved in zip(state.sightings, back):
        change = solved[:, -1] - solved[:, :-1] @ step
        s.pose = moved(*s.pose, change[:6])
        s.speed = None if s.speed is None else s.speed + change[6:]
    state.halos = {i: halo + d for (i, halo), d in zip(state.halos.items(), step[-len(state.halos) :])}
    sizes = {i: body.size * np.exp(np.clip(step[state.sizes(i)], -0.3, 0.3)) for i, body in state.bodies.items()}
    state.bodies = {i: replace(body, size=sizes[i]) for i, body in state.bodies.items()}


def misfit(sightings: Sequence[Sighting]) -> float:
    """Mean over all sightings."""
    return float(np.mean([apart(s.seen) for s in sightings]))


def apart(seen: Sight) -> float:
    """px^2 between the outline and the edges of a frame, mean over it: of the middle of every `TOGETHER` samples, for each alone scatters by half a
    px. One that found nothing is `FAR_OFF`, and none counts more."""
    off = np.where(seen.found.ok, np.nan_to_num(seen.found.offset), FAR_OFF)[~seen.lines.crease]
    if len(off) < TOGETHER:
        return FAR_OFF**2
    return float(np.mean(np.convolve(np.clip(off, -FAR_OFF, FAR_OFF), np.ones(TOGETHER) / TOGETHER, "valid") ** 2))
