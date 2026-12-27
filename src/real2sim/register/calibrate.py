"""One least-squares fit of the camera, the sizes, the rounding and the place of every box in one or two still pictures.

World as in `contract.geom`: the table is z = 0, the camera stands at (0, 0, height) and looks along +Y. Unknowns:

- camera: log focal length, principal point (kept near the picture's centre by a prior), pitch, roll, log height;
- one size for all boxes of a kind, each box's own difference from it, one rounding radius;
- first picture: x, y and yaw of each box, which stands on the table, and a small lean, because blocks are not cut exactly
  square; second picture: a free pose of each box, whose lowest face, edge or corner lies on the table;
- the round disc below the driver, if there is one: a circle on the table tells the tilt and the focal length better than
  blocks that may lean, but only while its outline is what the model says. A rounded rim or a lid out of level looks like
  another camera, so `disagreement` asks the boxes first;
- the stick that turns on it, if its frames are given: a rigid body on a circle at a steady rate.

Nothing in a picture tells the common length scale. It comes from the known size: every edge length has a prior with the
tolerance of the product (`tolerance`, in metres), so the longest edge sets the scale.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..contract import Camera, geom
from . import disc, stick
from .fit import Found, Lines, Picture, Solid, box, draw, hidden, moved, pose_rows, search, slopes, weights
from .start import SIGNS, camera_axes

TOUCH = 0.0003  # m, how well the lowest corners of a box at rest lie on the table
LEVEL = np.sin(np.radians(5))  # edges closer to the horizontal than this lie on the table as a whole
CAMERA = ("log_focal", "cx", "cy", "pitch", "roll", "log_height")
FIRST = [0, 3, 4, 5]  # what a first camera can tell of them: all but the principal point
STEP = np.array([1e-4, 1e-1, 1e-1, 1e-5, 1e-5, 1e-5])
FOLLOWS = 1e-3  # weight of an outline that is only carried along
FARTHEST = np.array([0.2, 30, 30, 0.1, 0.1, 0.2])  # one step may take the camera: edges are found only close by


@dataclass
class State:
    size: tuple[int, int]  # px
    camera: np.ndarray  # (6,) see CAMERA
    edges: np.ndarray  # (3,) m, the common size
    own: np.ndarray  # (B, 3) m, each box's difference from it
    radius: float  # m
    turn: np.ndarray  # (B, 4) which side is down in the first picture, at yaw 0
    place: (
        np.ndarray
    )  # (B, 5) first picture: x and y of the middle of the foot, yaw, lean as a turn about world x and y
    rest: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # box -> pose in the second picture
    disc: np.ndarray | None = None  # (7,) the numbers of a `disc.Disc`, seen in the first picture
    touching: tuple[int, ...] = ()  # the boxes in `rest` that lie or lean on the table, not only on each other
    stick: np.ndarray | None = None  # `stick.Turning.numbers`: the driver on the disc, seen in many frames

    def view(self, change: np.ndarray | float = 0.0) -> Camera:
        log_f, cx, cy, pitch, roll, log_h = self.camera + change
        T = np.eye(4)
        T[:3, :3] = camera_axes(np.asarray(pitch), np.asarray(roll))
        T[2, 3] = np.exp(log_h)
        f = np.exp(log_f)
        return Camera(self.size, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), T, np.array([0.0, 1.0]))

    def solid(self, b: int) -> Solid:
        return box(self.edges + self.own[b], self.radius)

    def standing(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        x, y, yaw, *lean = self.place[b]
        half = np.abs(geom.quat_to_mat(self.turn[b])[2]) @ (self.edges + self.own[b]) / 2
        lean = geom.rotvec_to_quat([*lean, 0])
        quat = geom.quat_mul(geom.rotvec_to_quat([0, 0, yaw]), self.turn[b])
        return np.array([x, y, 0]) + half * geom.quat_to_mat(lean)[:, 2], geom.quat_mul(lean, quat)

    def upright(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """The same block standing straight, its middle in the same place."""
        (x, y, _), (straight, quat) = self.standing(b)[0], replace(self, place=self.place * [1, 1, 1, 0, 0]).standing(b)
        return np.array([x, y, straight[2]]), quat

    def poses(self, picture: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        return self.rest if picture else {b: self.standing(b) for b in range(len(self.place))}


@dataclass
class Prior:
    size: np.ndarray  # (3,) m, the known size
    tolerance: np.ndarray  # (3,) m, how well it is known
    own: float = 0.0003  # m, between two boxes of one kind
    lean: float = 0.009  # rad, of a box that stands
    center_px: float = 10.0
    radius: float = 0.001  # m, of the rounded edges
    radius_sigma: float = 0.001
    lid_lean: float = np.radians(0.05)  # of the disc's lid against the table
    camera: tuple[np.ndarray, np.ndarray] | None = None  # of a first camera, its numbers `FIRST` and their sigmas
    lid: float = 1.0  # how much the outline of the disc counts beside the boxes; `FOLLOWS`: it tells the camera nothing


@dataclass
class Seen:
    """What one picture says about one box, or about the disc."""

    picture: int
    box: int  # -1: the disc
    lines: Lines
    found: Found
    rows: np.ndarray  # (N, unknowns)
    weight: np.ndarray  # (N,)


@dataclass
class Fit:
    state: State
    covariance: np.ndarray  # of all unknowns, in the order of `Layout`
    layout: Layout
    seen: list[Seen]
    scale: float  # measured line error / assumed line error; the covariance already contains it

    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))


@dataclass
class Layout:
    boxes: int
    rest: list[int]
    has_disc: bool = False
    stick_numbers: int = 0

    camera = slice(0, 6)
    edges = slice(6, 9)
    radius = 9

    def own(self, b: int) -> slice:
        return slice(10 + 3 * b, 13 + 3 * b)

    def place(self, b: int) -> slice:
        first = 10 + 3 * self.boxes + 5 * b
        return slice(first, first + 5)

    def pose(self, b: int) -> slice:
        first = 10 + 8 * self.boxes + 6 * self.rest.index(b)
        return slice(first, first + 6)

    @property
    def disc(self) -> slice:
        first = 10 + 8 * self.boxes + 6 * len(self.rest)
        return slice(first, first + 7 * self.has_disc)

    @property
    def stick(self) -> slice:
        return slice(self.disc.stop, self.disc.stop + self.stick_numbers)

    def __len__(self) -> int:
        return self.stick.stop


def _by_camera(state: State) -> Callable:
    """(N, 6) how samples at places in the world move along their normals when the camera's numbers change."""
    near = [[state.view(sign * step) for sign in (1, -1)] for step in np.diag(STEP)]

    def rows(world: np.ndarray, normal: np.ndarray) -> np.ndarray:
        change = [plus.project(world)[0] - minus.project(world)[0] for plus, minus in near]
        return np.stack([(c * normal).sum(1) / (2 * h) for c, h in zip(change, STEP)], -1)

    return rows


def look(state: State, layout: Layout, pictures: list[Picture], reach: float, lid: float = 1.0) -> list[Seen]:
    """Draw every box, find its lines, and differentiate. `lid`: see `Prior`."""
    camera, by_camera = state.view(), _by_camera(state)
    out = []

    for p, picture in enumerate(pictures):
        poses = state.poses(p)
        for b, (pos, quat) in poses.items():
            solid = state.solid(b)
            lines = draw(solid, camera, pos, quat)
            others = [(state.solid(o), *poses[o]) for o in poses if o != b]
            lines = lines[~hidden(lines, camera, others) & (lines.room > 1.5 * reach)]
            found = search(picture, lines, reach)
            R = geom.quat_to_mat(quat)
            arm = lines.local @ R.T
            g = slopes(camera, arm + pos, lines.normal)
            rows = np.zeros((len(lines), len(layout)))
            rows[:, layout.camera] = by_camera(arm + pos, lines.normal)
            inner = (lines.local - state.radius * lines.outward) / (state.edges / 2 + state.own[b] / 2 - state.radius)
            by_size = (g @ R) * inner / 2  # a surface point moves with the edge lengths and the radius
            if p == 0:  # the box stands on the table, so its centre rises with its height, and it leans about its foot
                up = np.abs(geom.quat_to_mat(state.turn[b])[2])
                by_size += g[:, 2:] * up / 2
                about_foot = np.cross(arm + [0, 0, pos[2]], g)
                rows[:, layout.place(b)] = np.c_[g[:, :2], np.cross(arm, g)[:, 2], about_foot[:, :2]]
            else:
                rows[:, layout.pose(b)] = np.concatenate([g, np.cross(arm, g)], 1)
            rows[:, layout.edges] = rows[:, layout.own(b)] = by_size
            rows[:, layout.radius] = ((g @ R) * (lines.outward - inner)).sum(1)
            out.append(Seen(p, b, lines, found, rows, weights(lines, found)))
    if state.disc is not None:
        blocks = [(state.solid(b), *pose) for b, pose in state.poses(0).items()]
        lines, found, by_disc = disc.look(state.disc, pictures[0], camera, blocks, max(reach, 2.0))
        rows = np.zeros((len(lines), len(layout)))
        rows[:, layout.camera], rows[:, layout.disc] = by_camera(lines.local, lines.normal), by_disc
        out.append(Seen(0, -1, lines, found, rows, lid * weights(lines, found)))
    return out


def _priors(state: State, layout: Layout, prior: Prior) -> tuple[np.ndarray, np.ndarray]:
    """(U, U) information and (U,) its product with the gap from the present values to the expected ones."""
    info, gap = np.zeros(len(layout)), np.zeros(len(layout))
    for where, sigma, miss in (
        (slice(1, 3), prior.center_px, np.array(state.size) / 2 - state.camera[1:3]),
        (layout.edges, prior.tolerance, prior.size - state.edges),
        (layout.radius, prior.radius_sigma, prior.radius - state.radius),
    ):
        info[where], gap[where] = 1 / sigma**2, miss
    for b in range(layout.boxes):
        info[layout.own(b)], gap[layout.own(b)] = 1 / prior.own**2, -state.own[b]
        lean = slice(layout.place(b).start + 3, layout.place(b).stop)
        info[lean], gap[lean] = 1 / prior.lean**2, -state.place[b, 3:]
    if prior.camera is not None:
        info[FIRST], gap[FIRST] = 1 / prior.camera[1] ** 2, prior.camera[0] - state.camera[FIRST]
    H, g = np.diag(info), info * gap
    for b in state.touching:
        height, by_pose, by_size, by_radius = touch(state.edges + state.own[b], state.radius, *state.rest[b])
        rows = np.zeros((len(height), len(layout)))
        rows[:, layout.pose(b)], rows[:, layout.radius] = by_pose, by_radius
        rows[:, layout.edges] = rows[:, layout.own(b)] = by_size
        H, g = H + rows.T @ rows / TOUCH**2, g - rows.T @ height / TOUCH**2
    if state.disc is not None:
        likely = disc.likely(prior.lid_lean)
        H[layout.disc, layout.disc] = likely
        g[layout.disc] = -likely @ state.disc
    return H, g


def _add_stick(H, g, state: State, layout: Layout, sights: list[stick.Sight], anchor: np.ndarray, reach: float):
    """The frames of the turning stick, and what ties it to the disc."""
    lid, first = state.disc, layout.disc.start
    lean = np.arange(first + 5, first + 7)
    where = np.r_[np.arange(len(layout))[layout.stick], lean, np.arange(6)]
    axis = np.array([*lid[:2], lid[3]]), lid[5:]
    more, pull, offsets, looked = stick.equations(
        sights, state.view(), state.stick, reach, axis=axis, by_camera=_by_camera(state)
    )
    H[np.ix_(where, where)] += more
    g[where] += pull
    more, pull = stick.loose(state.stick, anchor)
    H[layout.stick, layout.stick] += more
    g[layout.stick] += pull
    miss, rows = stick.on_lid(state.stick, lid)
    rows, where = rows / stick.ON_LID[:, None], np.r_[layout.stick.start + np.arange(stick.FORM), first + np.arange(7)]
    H[np.ix_(where, where)] += rows.T @ rows
    g[where] -= rows.T @ (miss / stick.ON_LID)
    return offsets, looked


def touch(size: np.ndarray, radius: float, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, ...]:
    """The corners with which a box at rest lies on the table: four, two or one. For each of them its height, (K,) m, and
    how that changes with the pose (K, 6), with the edge lengths (K, 3) and with the radius (K,)."""
    R = geom.quat_to_mat(quat)
    up = R[2]
    signs = SIGNS[((np.abs(up) < LEVEL) | (SIGNS * up < 0)).all(1)]
    corners = signs * (size / 2 - radius)
    arm = corners @ R.T
    by_pose = np.concatenate([np.tile([0.0, 0, 1], (len(arm), 1)), np.cross(arm, [0.0, 0, 1])], 1)
    return pos[2] + arm[:, 2] - radius, by_pose, signs * up / 2, -(signs @ up) - 1


def alone(seen: Seen, state: State, layout: Layout, own: float) -> np.ndarray:
    """(6, 6) what the picture says about the pose of a box if camera and usual size are right and only its own size is
    open by `own`, m. A larger box further away looks the same: without this its distance would seem to be known."""
    b = seen.box
    pos, quat = state.poses(seen.picture)[b]
    rows, by_size = pose_rows(state.view(), seen.lines, pos, quat), seen.rows[:, layout.own(b)]
    if seen.picture == 0:  # there it contains that the centre rises with the height of the box
        by_size = by_size - rows[:, 2:3] * np.abs(geom.quat_to_mat(state.turn[b])[2]) / 2
    weighted = rows * seen.weight[:, None]
    both, size = weighted.T @ by_size, by_size.T @ (by_size * seen.weight[:, None]) + np.eye(3) / own**2
    return weighted.T @ rows - both @ np.linalg.solve(size, both.T)


def _changed(state: State, layout: Layout, d: np.ndarray) -> State:
    radius = float(np.clip(state.radius + d[layout.radius], 0, 0.2 * (state.edges + state.own).min()))
    own = np.stack([state.own[b] + d[layout.own(b)] for b in range(layout.boxes)])
    place = np.stack([state.place[b] + d[layout.place(b)] for b in range(layout.boxes)])
    rest = {b: moved(*pose, d[layout.pose(b)]) for b, pose in state.rest.items()}
    camera, edges = state.camera + d[layout.camera], state.edges + d[layout.edges]
    round_one = None if state.disc is None else state.disc + d[layout.disc]
    turning = None if state.stick is None else stick.changed(state.stick, d[layout.stick])
    return replace(
        state, camera=camera, edges=edges, own=own, radius=radius, place=place, rest=rest, disc=round_one, stick=turning
    )


def fit(
    state: State,
    pictures: list[Picture],
    prior: Prior,
    reach: tuple[float, ...] = (6, 4, 2.5, 1.5, 1.5),
    steps: int = 4,
    sights: list[stick.Sight] = (),
) -> Fit:
    """`state` is right within about `reach[0]` px. Boxes in `state.rest` are seen in the second picture, `state.stick` in
    the frames `sights`."""
    layout = Layout(
        len(state.place), sorted(state.rest), state.disc is not None, 0 if state.stick is None else len(state.stick)
    )
    anchor = None if state.stick is None else np.r_[state.stick[:3], 0, 0, state.stick[5:]]
    for distance in reach:
        for _ in range(steps):
            seen = look(state, layout, pictures, distance, prior.lid)
            H, g = _priors(state, layout, prior)
            for s in seen:
                H += s.rows.T @ (s.rows * s.weight[:, None])
                g += s.rows.T @ (s.weight * np.nan_to_num(s.found.offset))
            if anchor is not None:
                _add_stick(H, g, state, layout, sights, anchor, distance)
                more, pull = stick.steady(sights, state.stick)
                H[layout.stick, layout.stick] += more
                g[layout.stick] += pull
            size = np.sqrt(np.diag(H).clip(1e-12))
            damped = H / size / size[:, None] + 1e-6 * np.eye(len(H))
            step = np.linalg.solve(damped, g / size) / size
            state = _changed(state, layout, step / max(1, np.abs(step[layout.camera] / FARTHEST).max()))
    seen = look(state, layout, pictures, reach[-1], prior.lid)
    H = _priors(state, layout, prior)[0]
    scale = line_error(seen)
    H += sum(s.rows.T @ (s.rows * s.weight[:, None]) for s in seen) / scale**2
    if anchor is not None:
        _add_stick(H, np.zeros(len(H)), state, layout, sights, anchor, reach[-1])
        H[layout.stick, layout.stick] += stick.steady(sights, state.stick)[0]
    size = np.sqrt(np.diag(H))
    return Fit(state, np.linalg.inv(H / size / size[:, None]) / size / size[:, None], layout, seen, scale)


def disagreement(fewer: Fit, more: Fit) -> np.ndarray:
    """(6,) by how many sigmas the camera of `more` is off that of `fewer`, when `more` uses all that `fewer` does and
    something else. What both use errs alike in both, so their difference may only be as large as the gain in variance
    (Hausman's test), or 0.3 sigmas, because the edges found are not quite the same ones."""
    few, many = (np.diag(f.covariance)[Layout.camera] for f in (fewer, more))
    return np.abs(more.state.camera - fewer.state.camera) / np.sqrt(np.maximum(few - many, 0.09 * few))


def by_scene(state: State, layout: Layout, numbers: np.ndarray, sights: list[stick.Sight]) -> np.ndarray:
    """(N, U) how the numbers of a fitted driver follow a change of the unknowns in `layout`: camera and disc."""
    layout = replace(layout, stick_numbers=0)
    whole = replace(layout, stick_numbers=len(numbers))
    H = np.zeros((len(whole), len(whole)))
    _add_stick(H, np.zeros(len(H)), replace(state, stick=numbers), whole, sights, numbers, 1.5)
    return -np.linalg.solve(H[whole.stick, whole.stick], H[whole.stick, : len(layout)])


def carried(result: Fit, numbers: np.ndarray, sights: list[stick.Sight]) -> np.ndarray:
    """(N, N) covariance of the driver's numbers that comes only from camera and disc being known no better than `result`
    says. A focal length that is 2 % wrong changes the speed far more than the noise in the picture does."""
    follow = by_scene(result.state, result.layout, numbers, sights)
    known = follow.shape[1]
    return follow @ result.covariance[:known, :known] @ follow.T


def line_error(seen: list[Seen]) -> float:
    """Measured scatter of whole lines about the fit, relative to the one `weights` assumes; not below 1."""
    total, count = 0.0, 0.0
    for s in seen:
        outline = s.found.ok & (~s.lines.crease | (s.box < 0))
        for e in np.unique(s.lines.edge[outline]):
            on = (s.lines.edge == e) & outline
            total += (s.weight[on] * s.found.offset[on]).sum() ** 2 / s.weight[on].sum()
            count += 1
    unknown = seen[0].rows.shape[1] if seen else 0
    # Two numbers per line (place and direction) against the unknowns: this share of the scatter is left in the residuals.
    left = max(0.3, 1 - unknown / max(2 * count, 1))
    return float(np.sqrt(max(1.0, total / max(count, 1) / left)))
