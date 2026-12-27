"""One least-squares fit of the camera, the sizes, the rounding and the place of every box in one or two still pictures.

World as in `contract.geom`: the table is z = 0, the camera stands at (0, 0, height) and looks along +Y. Unknowns:

- camera: log focal length, principal point (kept near the picture's centre by a prior), pitch, roll, log height;
- one size for all boxes of a kind, each box's own difference from it, one rounding radius;
- first picture: x, y and yaw of each box, which stands on the table, and a small lean, because blocks are not cut exactly
  square; second picture: a free pose of each box;
- the round disc below the driver, if there is one: a circle on the table tells the tilt and the focal length better than
  blocks that may lean.

Nothing in a picture tells the common length scale. It comes from the known size: every edge length has a prior with the
tolerance of the product (`tolerance`, in metres), so the longest edge sets the scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..contract import Camera, geom
from . import disc
from .fit import Found, Lines, Picture, Solid, box, draw, hidden, moved, search, slopes, weights
from .start import camera_axes

CAMERA = ("log_focal", "cx", "cy", "pitch", "roll", "log_height")
STEP = np.array([1e-4, 1e-1, 1e-1, 1e-5, 1e-5, 1e-5])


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

    def __len__(self) -> int:
        return self.disc.stop


def look(state: State, layout: Layout, pictures: list[Picture], reach: float) -> list[Seen]:
    """Draw every box, find its lines, and differentiate."""
    camera = state.view()
    near = [[state.view(sign * step) for sign in (1, -1)] for step in np.diag(STEP)]
    out = []

    def by_camera(world: np.ndarray, normal: np.ndarray) -> np.ndarray:
        change = [plus.project(world)[0] - minus.project(world)[0] for plus, minus in near]
        return np.stack([(c * normal).sum(1) / (2 * h) for c, h in zip(change, STEP)], -1)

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
        out.append(Seen(0, -1, lines, found, rows, weights(lines, found)))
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
    H, g = np.diag(info), info * gap
    if state.disc is not None:
        H[layout.disc, layout.disc] = disc.LIKELY
        g[layout.disc] = -disc.LIKELY @ state.disc
    return H, g


def _changed(state: State, layout: Layout, d: np.ndarray) -> State:
    radius = float(np.clip(state.radius + d[layout.radius], 0, 0.2 * (state.edges + state.own).min()))
    own = np.stack([state.own[b] + d[layout.own(b)] for b in range(layout.boxes)])
    place = np.stack([state.place[b] + d[layout.place(b)] for b in range(layout.boxes)])
    rest = {b: moved(*pose, d[layout.pose(b)]) for b, pose in state.rest.items()}
    camera, edges = state.camera + d[layout.camera], state.edges + d[layout.edges]
    round_one = None if state.disc is None else state.disc + d[layout.disc]
    return replace(state, camera=camera, edges=edges, own=own, radius=radius, place=place, rest=rest, disc=round_one)


def fit(
    state: State,
    pictures: list[Picture],
    prior: Prior,
    reach: tuple[float, ...] = (6, 4, 2.5, 1.5, 1.5),
    steps: int = 4,
) -> Fit:
    """`state` is right within about `reach[0]` px. Boxes in `state.rest` are seen in the second picture."""
    layout = Layout(len(state.place), sorted(state.rest), state.disc is not None)
    for distance in reach:
        for _ in range(steps):
            seen = look(state, layout, pictures, distance)
            H, g = _priors(state, layout, prior)
            for s in seen:
                H += s.rows.T @ (s.rows * s.weight[:, None])
                g += s.rows.T @ (s.weight * np.nan_to_num(s.found.offset))
            size = np.sqrt(np.diag(H).clip(1e-12))
            damped = H / size / size[:, None] + 1e-6 * np.eye(len(H))
            state = _changed(state, layout, np.linalg.solve(damped, g / size) / size)
    seen = look(state, layout, pictures, reach[-1])
    H = _priors(state, layout, prior)[0]
    scale = line_error(seen)
    H += sum(s.rows.T @ (s.rows * s.weight[:, None]) for s in seen) / scale**2
    return Fit(state, np.linalg.inv(H), layout, seen, scale)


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
