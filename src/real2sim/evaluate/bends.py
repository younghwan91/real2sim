"""How close a thing that bends is to the real one: a weight that a hand lets down on a pillow.

Nobody sees the nodes of a soft thing. The film shows where the weight is, the outline of the pillow, the dark cord along its
seam, and followed points on its cloth. A simulation is asked for the same things through the same camera, and compared when it
has sunk as deep as the film: the time belongs to the hand. What every number means stands in `gates-weight-on-pillow.toml`,
which also holds the numbers of `Rules`.

px are those of a picture 640 wide, except for rows and columns, which are those of the working grid.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, cKDTree

from ..contract import Assets, Camera, Clip, Masks, Poses, Refused, Rollout, Scene, Tracks, geom, mesh
from . import drawn, gates, seam
from .motion import WIDTH, soft_tables, solids

CLOTH, CORD, COAT, STEEL, ROPE, OTHER = 1, 2, 3, 4, 5, 6  # what a pixel of a drawn picture shows
FINE = 2  # the drawing's pixels per pixel of the working grid
TOUCHED = 0.1  # px that the cord goes down on average when the weight has touched the film's pillow
FREE = 5.0  # px: a followed point this near to the cord is left out, the cord has its own lines
SAME_DEPTH = 0.005  # of the film's sinking: so near at its end a run counts as being as deep
TOPPLED = 15.0  # deg of lean from which on a run says nothing about the hand
STANDS, PAUSE = 0.15, 6  # px that a weight may sink in this many frames and more, and still it stands
G = 9.81
Numbers = dict[str, float | None]


@dataclass(frozen=True)
class Rules:
    """The table `clip` of the gate file."""

    crop: list[int]
    still: list[int]
    before: list[int]
    fit_until: int
    end_s: float
    shares: list[float]
    let_go: list[float]
    square_px: float
    points_least: int
    squares_least: int
    far_m: float
    overlap_m: float
    cell: list[float]
    folds: list[float]
    aside: int
    alike: float
    let_go_most: float = 0.6
    above_end_m: list[float] = field(default_factory=list)
    force_band: list[list[float]] = field(default_factory=list)

    @classmethod
    def read(cls, file: str) -> Rules:
        return cls(**gates.rules(file))


@dataclass(frozen=True, eq=False)
class State:
    """How the soft thing looks at one moment."""

    cord: np.ndarray  # (C,) row in every column, NaN where it is not seen
    mask: np.ndarray  # (H, C) bool, its visible pixels
    points: np.ndarray | None = None  # (N, 2) px, places of the followed points; NaN: not seen


@dataclass(frozen=True, eq=False)
class Stand:
    """Where the weight is and how it stands, one row for every moment."""

    place: np.ndarray  # (T, 2) px, its origin in the picture
    lean: np.ndarray  # (T,) deg of its own axis from upright, to the right in the picture
    nod: np.ndarray  # (T,) deg away from the camera
    turn: np.ndarray  # (T,) deg about the vertical, without jumps

    @classmethod
    def of(cls, pos: np.ndarray, quat: np.ndarray, camera: Camera) -> Stand:
        turned = geom.quat_to_mat(quat)
        right, ahead = camera.T()[:3, 0], np.cross([0, 0, 1.0], camera.T()[:3, 0])
        up, side = turned[..., 2], turned[..., 0]
        lean, nod = (np.degrees(np.arctan2(up @ way, up[..., 2])) for way in (right, ahead))
        turn, known = np.degrees(np.arctan2(side[..., 1], side[..., 0])), np.isfinite(side[..., 0])
        turn[known] = np.unwrap(turn[known], period=360)
        return cls(_px(camera.project(pos)[0], camera), lean, nod, turn)


def _px(grid: np.ndarray, camera: Camera) -> np.ndarray:
    return grid * (WIDTH / camera.size[0])


# --- the film --------------------------------------------------------------------------------------


class Film:
    """What the recording shows of the soft `thing` and of the `weight`. Rows are frames of the clip."""

    def __init__(
        self, rules: Rules, clip: Clip, masks: Masks, poses: Poses, camera: Camera, thing: str, weight: str,
        tracks: Tracks | None = None,
    ) -> None:  # fmt: skip
        self.rules, self.clip, self.camera, self.t = rules, clip, camera, clip.t
        self.columns = rules.crop[2]
        self._seen, self._rows = masks.mask(thing)[:, :, : self.columns], masks.frames
        self.stand, self.poses = Stand.of(*poses.at(weight, clip.t), camera), poses
        self.last = np.flatnonzero(clip.t > clip.t[-1] - rules.end_s + 1e-9)
        self._tracks = None
        if tracks is not None and thing in tracks.objects:
            self._tracks, self._mine = tracks, np.flatnonzero(tracks.object == tracks.objects.index(thing))
        self.start = self.state([rules.still[1]])

    def state(self, frames: list[int] | np.ndarray) -> State:
        """Over some frames that follow each other: the mean picture, the pixels that most of them have, the mean places."""
        frames = np.asarray(frames)
        picture = self.clip.read(int(frames[0]), int(frames[-1]) + 1)[:, :, : self.columns].mean(0, dtype=np.float32)
        mask = self._seen[np.searchsorted(self._rows, frames)].mean(0) > 0.5
        return State(seam.in_picture(picture, mask), mask, self._places(frames))

    def _places(self, frames: np.ndarray) -> np.ndarray | None:
        if self._tracks is None:
            return None
        rows = np.flatnonzero(np.isin(self._tracks.frames, frames))
        uv, seen = self._tracks.uv[rows][:, self._mine], self._tracks.visible[rows][:, self._mine]
        many = seen.sum(0)
        mean = np.where(seen[..., None], uv, 0).sum(0) / np.maximum(many, 1)[:, None]
        return _px(np.where((many > len(rows) / 2)[:, None], mean, np.nan), self.camera)

    def start_seen(self, masks: Masks, things: list[str]) -> np.ndarray:
        """(H, C) bool: the pixels that these things cover in the last still frame."""
        row = int(np.searchsorted(masks.frames, self.rules.still[1]))
        return np.any([masks.mask(i)[row][:, : self.columns] for i in things if i in masks.bits], 0)

    @cached_property
    def contact(self) -> float:
        """The frame, with a fraction, at which the weight touches: the cord begins to go down."""
        before = 0.0
        for n in range(self.rules.still[1] + 1, len(self.t)):
            shift = _px(np.nanmean(self.state([n]).cord - self.start.cord), self.camera)
            if shift >= TOUCHED:
                return n - 1 + (TOUCHED - before) / (shift - before)
            before = float(shift)
        raise Refused("nothing_touched", "the cord of the pillow never goes down in the film")

    @cached_property
    def touch_row(self) -> float:
        """px, the height of the weight at its contact; both sides count the sinking from here."""
        return float(np.interp(self.contact, np.arange(len(self.t)), self.stand.place[:, 1]))

    @cached_property
    def sunk(self) -> np.ndarray:
        """(F,) px"""
        return self.stand.place[:, 1] - self.touch_row

    @property
    def depth(self) -> float:
        """px, the sinking at the end."""
        return float(self.sunk[self.last].mean())

    @cached_property
    def moments(self) -> dict[str, tuple[np.ndarray, State, float]]:
        """name -> (frames, state, px of sinking): the shares of the depth, the last frame a fit has seen, and the end."""
        after = np.arange(len(self.t)) >= self.contact
        frames = {
            f"{share:.0%}": [int(np.argmax(after & (self.sunk >= share * self.depth)))] for share in self.rules.shares
        }
        frames |= {"fit": [self.rules.fit_until], "end": self.last}
        return {name: (np.asarray(f), self.state(f), float(self.sunk[f].mean())) for name, f in frames.items()}


# --- a simulation ----------------------------------------------------------------------------------


class Run:
    """One rollout, asked for what the film shows."""

    def __init__(self, rollout: Rollout, film: Film, look: Look, weight_n: float | None = None) -> None:
        self.rollout, self.film, self.look = rollout, film, look
        self.stand = Stand.of(*rollout.at(look.weight, rollout.t), film.camera)
        self.sunk = self.stand.place[:, 1] - film.touch_row
        touch = [c["t"] for c in rollout.contacts if {c["a"], c["b"]} == {look.weight, look.thing}]
        self.touch = min(touch, default=None)
        ends = np.interp(film.t[film.last], rollout.t, self.sunk)
        self.depth = float(ends.mean())
        rope = next((r for r in rollout.rope_pull if r == look.rope), None)
        late = rollout.t > film.t[-1] - film.rules.end_s
        self.share = float(rollout.rope_pull[rope][late].mean() / weight_n) if rope and weight_n else None

    def reaches(self, depth: float) -> float | None:
        """The clip time at which it has sunk so far for the first time."""
        if self.touch is None:
            return None
        k = int(np.argmax((self.rollout.t >= self.touch) & (self.sunk >= depth)))
        if self.sunk[k] < depth or k == 0:
            return None
        before, now = self.sunk[k - 1 : k + 1]
        share = (depth - before) / (now - before) if now > before else 1.0
        return float(self.rollout.t[k - 1] + np.clip(share, 0, 1) * (self.rollout.t[k] - self.rollout.t[k - 1]))

    def when(self, name: str) -> float | None:
        """The clip time that belongs to a moment of the film: the same depth."""
        depth = self.film.moments[name][2]
        if name == "end" and self.touch is not None and abs(self.depth - depth) <= SAME_DEPTH * depth:
            return float(self.film.t[self.film.last].mean())
        return self.reaches(depth)

    @cached_property
    def moments(self) -> dict[str, State | None]:
        times = {name: self.when(name) for name in self.film.moments}
        return {name: None if t is None else self.look.state(self.rollout, t) for name, t in times.items()}

    @cached_property
    def start(self) -> State:
        return self.look.state(self.rollout, float(self.rollout.t[0]))

    def mean(self, values: np.ndarray, t: np.ndarray) -> float:
        """Of a table with a row for every sample, over some clip times."""
        return float(np.interp(t, self.rollout.t, values).mean())

    def at_end(self, values: np.ndarray) -> float:
        return self.mean(values, self.film.t[self.film.last])


class Look:
    """How a rollout is seen through a camera: which pixels show the soft thing, its cord, or something else."""

    def __init__(self, assets: Assets, camera: Camera, columns: int, thing: str, weight: str, rope: str | None) -> None:
        self.assets, self.camera, self.columns = assets, camera, columns
        self.thing, self.weight, self.rope = thing, weight, rope
        self.ties: tuple[np.ndarray, np.ndarray] | None = None
        self.meshes = {}
        for a in assets.items:
            if a.role != "background":
                shape, made_of = mesh.read_obj(assets.visual_path(a.id)), drawn.groups(assets.visual_path(a.id))
                number = np.full(len(shape.faces), ROPE if a.id == rope else OTHER)
                if a.id == thing:
                    number = np.where(made_of == "piping", CORD, CLOTH)
                elif a.id == weight:
                    number = np.where(made_of == "steel", STEEL, COAT)
                self.meshes[a.id] = shape.vertices, shape.faces, number
        if not (self.meshes[thing][2] == CORD).any():
            raise Refused("no_cord", f"the drawn mesh of {thing} has no part `piping`")

    def through(self, camera: Camera, columns: int) -> Look:
        other = object.__new__(Look)
        other.__dict__ |= self.__dict__ | {"camera": camera, "columns": columns, "ties": None}
        return other

    def tie(self, tracks: Tracks) -> np.ndarray:
        """Binds the followed points to their places on the drawn mesh, because they were followed in pictures of it: they go where it
        goes, whatever carries it. (N,) which of the points on the thing are bound."""
        nodes, cells = self.assets.outside(self.thing)
        columns, which, weights = tracks.ties(self.thing, cells)
        vertices, faces, _ = self.meshes[self.thing]
        mine = np.flatnonzero(tracks.object == tracks.objects.index(self.thing))
        bound = np.isin(mine, columns)
        self.ties = np.zeros((len(mine), 3), int), np.full((len(mine), 3), np.nan)
        self.ties[0][bound], self.ties[1][bound] = mesh.lay(mesh.carry(nodes, which, weights), vertices, faces)
        return bound

    def points(self, rollout: Rollout, t: float) -> np.ndarray:
        """(N, 3) m, the followed points."""
        return mesh.carry(rollout.surface(self.assets, self.thing, t), *self.ties)

    def picture(self, rollout: Rollout, t: float) -> np.ndarray:
        """(H * FINE, C * FINE) which thing or part each pixel of the crop shows."""
        things = []
        for i, (vertices, faces, number) in self.meshes.items():
            if i in rollout.soft:
                placed = rollout.surface(self.assets, i, t)
            elif i in rollout.pos or i in rollout.rope_top:
                pos, quat = rollout.at(i, t)
                placed = vertices @ geom.quat_to_mat(quat).T + pos
            else:
                continue
            things.append((placed, faces, number))
        return drawn.show(things, self.camera, FINE)[:, : self.columns * FINE]

    def state(self, rollout: Rollout, t: float) -> State:
        picture = self.picture(rollout, t)
        shows = np.isin(picture, (CLOTH, CORD)).reshape(len(picture) // FINE, FINE, self.columns, FINE)
        points = None
        if self.ties is not None:
            points = _px(self.camera.project(self.points(rollout, t))[0], self.camera)
        return State(seam.on_mesh(picture == CORD, FINE), shows.mean((1, 3)) >= 0.5, points)


# --- shapes at equal depth -------------------------------------------------------------------------


def border(mask: np.ndarray, edge: int = 3, least: int = 50) -> np.ndarray:
    """(P, 2) x and y of the pixels at the border of a mask, on the working grid. Without what lies at the edge of the picture,
    and without holes and islands smaller than `least`."""
    import cv2

    mask = mask.astype(np.uint8)
    for kind in (1, 0):
        _, label, stats, _ = cv2.connectedComponentsWithStats((mask == kind).astype(np.uint8), connectivity=4)
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < least)
        mask[np.isin(label, small[small > 0])] = 1 - kind
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    y, x = np.nonzero(mask - cv2.erode(mask, cross, borderValue=1))
    height, width = mask.shape
    use = (x >= edge) & (x < width - edge) & (y >= edge) & (y < height - edge)
    return np.stack([x[use], y[use]], 1) + 0.5


def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(P + Q,) distances from the points of either set to the nearest of the other."""
    if not len(a) or not len(b):
        return np.array([np.inf])
    return np.concatenate([cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]])


@dataclass(frozen=True, eq=False)
class Squares:
    """Followed points gathered in squares of the start picture: (S, N) which points belong to which."""

    member: np.ndarray

    @classmethod
    def of(cls, start: np.ndarray, use: np.ndarray, rules: Rules) -> Squares:
        square = np.floor(np.where(use[:, None], start, 0) / rules.square_px).astype(int)
        names = np.unique(square[use], axis=0) if use.any() else np.empty((0, 2), int)
        member = (square[None] == names[:, None]).all(-1) & use
        return cls(member[member.sum(1) >= rules.points_least])

    def __len__(self) -> int:
        return len(self.member)

    def middle(self, moved: np.ndarray) -> np.ndarray:
        """(S, 2) the median movement in every square."""
        return np.stack([np.median(moved[m], 0) for m in self.member]) if len(self) else np.empty((0, 2))


def front(
    film: Film, run: Run, use: np.ndarray, least: int, name: str, names: list[str] | None = None
) -> tuple[Numbers, Squares]:
    """The movement of the pillow's front since the start, simulation against film, over all moments together and at each."""
    names = names or [n for n in film.moments if n != "fit"]
    start = film.start.points
    for n in names:
        use = use & np.isfinite(film.moments[n][1].points).all(1)
    squares, out = Squares.of(start, use, film.rules), {f"{name}_squares": 0.0, f"{name}_off_share": None}
    out[f"{name}_squares"] = float(len(squares))
    wrong, moved = [], []
    for n in names:
        state = run.moments[n]
        want = squares.middle(film.moments[n][1].points - start)
        out[f"{name}_moved_px_{n}"] = _rms(want)
        if state is not None and len(squares) >= least:
            got = squares.middle(state.points - run.start.points)
            wrong.append((got - want) ** 2)
            moved.append(want**2)
            out[f"{name}_off_px_{n}"], out[f"{name}_off_share_{n}"] = _rms(got - want), _rms(got - want) / _rms(want)
    if len(wrong) == len(names):
        out[f"{name}_off_share"] = float(np.sqrt(np.sum(wrong) / np.sum(moved)))
    return out, squares


def _rms(moved: np.ndarray) -> float:
    return float(np.sqrt((moved**2).sum(-1).mean())) if len(moved) else np.nan


def lines(film: Film, run: Run, names: list[str] | None = None) -> Numbers:
    """Cord and outline at equal depth: the worst of the moments, and each by itself. The kink is that of the last of them."""
    out: Numbers = {}
    names = names or [n for n in film.moments if n != "fit"]
    for what in ("piping", "outline"):
        found = {}
        for n in names:
            real, made = film.moments[n][1], run.moments[n]
            if made is None:
                continue
            if what == "outline":
                far = apart(border(real.mask), border(made.mask))
            elif np.isfinite(real.cord).mean() >= 0.9 and np.isfinite(made.cord).any():
                far = seam.both_ways(real.cord, made.cord)
            else:
                continue
            found[n] = _px(np.percentile(far, [50, 95]), film.camera)
            out |= {f"{what}_median_px_{n}": float(found[n][0]), f"{what}_p95_px_{n}": float(found[n][1])}
        whole = len(found) == len(names)
        for k, kind in enumerate(("median", "p95")):
            out[f"{what}_{kind}_px"] = float(max(f[k] for f in found.values())) if whole else None
    last = run.moments[names[-1]]
    left = np.nan if last is None else seam.kink(last.cord, film.moments[names[-1]][1].cord)
    out["piping_kink_px"] = float(_px(left, film.camera)) if np.isfinite(left) else None
    return out


def rim(film: Film, run: Run, wide: int = 40) -> Numbers:
    """How much higher than in the film the cloth stands in front of the weight, at each moment: the upper edge of the lowest stretch of
    the pillow, in the middle `wide` columns of the weight. No line asks for it, but the eye sees it first."""
    out: Numbers = {}
    for name, (frames, real, _) in film.moments.items():
        made = run.moments[name]
        middle = int(film.stand.place[frames, 0].mean() * film.camera.size[0] / WIDTH)
        columns = slice(max(middle - wide // 2, 0), middle + wide // 2)
        tops = [_front_edge(s.mask[:, columns]) for s in (real, made) if s is not None]
        out[f"rim_higher_px_{name}"] = _nan(_px(tops[0] - tops[1], film.camera)) if len(tops) == 2 else None
    return out


def _front_edge(mask: np.ndarray) -> float:
    """Median row, over the columns, at which the lowest stretch of the mask begins."""
    ends = np.diff(mask.astype(np.int8), axis=0, prepend=0)
    first = [np.flatnonzero(column == 1) for column in ends.T]
    return float(np.median([f[-1] for f in first if len(f)])) if any(len(f) for f in first) else np.nan


def ahead(film: Film, run: Run, squares: Squares | None) -> Numbers:
    """What happens between the last frame that a fit has seen and the end."""
    out: Numbers = {"ahead_rise_off": None, "ahead_off_share": None}
    made = [run.moments["fit"], run.moments["end"]]
    real = [film.moments["fit"][1], film.moments["end"][1]]
    if None in made:
        return out
    done = []
    for start, sides in ((film.start.cord, real), (run.start.cord, made)):
        then, at_end = (np.nanmean(s.cord - start) for s in sides)
        done.append(float(then / at_end))
    out |= {"ahead_rise_film": done[0], "ahead_rise_simulated": done[1], "ahead_rise_off": abs(done[1] - done[0])}
    if squares is None or len(squares) < film.rules.squares_least:
        return out
    wrong, moved = [], []
    want, got = (squares.middle(sides[1].points - sides[0].points) for sides in (real, made))
    wrong.append(((got - want) ** 2).sum(-1))
    moved.append((want**2).sum(-1))
    size = round(film.rules.square_px * film.camera.size[0] / WIDTH)
    want, got = (_across(sides[0].cord, sides[1].cord, size) * WIDTH / film.camera.size[0] for sides in (real, made))
    both = np.isfinite(want) & np.isfinite(got)
    wrong.append((got - want)[both] ** 2)
    moved.append(want[both] ** 2)
    out["ahead_off_share"] = float(np.sqrt(np.concatenate(wrong).sum() / np.concatenate(moved).sum()))
    return out


def _across(before: np.ndarray, after: np.ndarray, size: int) -> np.ndarray:
    """(K,) how far a line has moved across itself, mean over pieces of `size` columns."""
    slope = np.gradient(before)
    moved = (after - before) / np.sqrt(1 + slope**2)
    pieces = moved[: len(moved) // size * size].reshape(-1, size)
    return np.where(np.isfinite(pieces).mean(1) > 0.5, _mean(pieces), np.nan)


def _mean(pieces: np.ndarray) -> np.ndarray:
    known = np.isfinite(pieces)
    return np.where(known, pieces, 0).sum(1) / np.maximum(known.sum(1), 1)


def side_view(film: Film, run: Run, look: Look, clip: Clip, window: list[int]) -> Numbers:
    """The cord in a view that neither shape nor fit has seen: (x0, y0, x1, y1) of the working grid. How far off the drawn cord is
    at the start is taken off column by column, so that only the motion counts."""
    x0, y0, x1, y1 = window
    inside = np.zeros((y1, x1 - x0), bool)
    inside[y0:] = True

    def filmed(frames: np.ndarray) -> np.ndarray:
        shown = clip.read(int(frames[0]), int(frames[-1]) + 1)[:, :y1, x0:x1].mean(0, dtype=np.float32)
        return seam.in_picture(shown, inside)

    def made(t: float) -> np.ndarray:
        return look.state(run.rollout, t).cord[x0:x1]

    t = run.when("end")
    start, end = filmed(np.array([film.rules.still[1]])), filmed(film.last)
    way = float(np.median(seam.both_ways(start, end)))
    off = made(float(run.rollout.t[0])) - start
    out: Numbers = {"way_px": _px(way, film.camera), "start_off_px": _px(_nan(np.nanmedian(np.abs(off))), film.camera)}
    if t is None or np.isfinite(off).mean() < 0.5:
        return out | {"share": None}
    return out | {"share": float(np.median(seam.both_ways(made(t) - off, end))) / way}


def _nan(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


# --- the weight ------------------------------------------------------------------------------------


def way(film: Film, run: Run, frames: np.ndarray) -> np.ndarray:
    """(F,) px that the run is deeper than the film in these frames, on the film's clock."""
    return np.interp(film.t[frames], run.rollout.t, run.sunk) - film.sunk[frames]


def judged(film: Film, run: Run, scene: Scene | None) -> Numbers:
    """What the drawn run does at the film's own clock."""
    out: Numbers = dict.fromkeys(
        ("contact_off_frames", "way_rms_share", "sinking_off_share", "climb_px", "before_contact_px")
    )
    if run.touch is None:
        return out
    frames = np.arange(len(film.t))
    out["contact_frame"] = float(np.interp(run.touch, film.t, frames))
    out["contact_off_frames"] = abs(out["contact_frame"] - film.contact)
    late = way(film, run, frames[frames >= film.contact])
    out["way_rms_share"] = float(np.sqrt(np.mean(late**2)) / film.depth)
    out["way_max_share"] = float(np.abs(late).max() / film.depth)
    out["sinking_px"], out["sinking_film_px"] = run.depth, film.depth
    out["sinking_off_share"] = abs(run.depth / film.depth - 1)
    sunk = run.sunk[run.rollout.t >= run.touch]
    out["climb_px"] = float((np.maximum.accumulate(sunk) - sunk).max())
    if scene is not None:
        moved: dict[str, float] = {}
        early = run.rollout.soft_t < run.touch
        for i, name, places in soft_tables(run.rollout):
            begin = {"soft": scene.soft0, "cover": scene.cover0}.get(name, {i: places[0]})[i]
            first = film.camera.project(begin)[0]
            for x in places[early]:
                far = float(np.linalg.norm(film.camera.project(x)[0] - first, axis=-1).max())
                moved[name] = max(moved.get(name, 0.0), far)
        out["before_contact_px"] = float(_px(np.array(max(moved.values(), default=0.0)), film.camera))
        # A filling may creep inside of a loose cover: the line counts it, nobody sees it. The last table is what is seen
        out["before_contact_seen_px"] = float(
            _px(np.array([*moved.values(), 0.0][max(len(moved) - 1, 0)]), film.camera)
        )
    return out


def stands(film: Film, run: Run, rows: np.ndarray | None = None, t: np.ndarray | None = None) -> Numbers:
    """How the weight stands against the film: at the end, or the film in the frames `rows` and the run at the clip times `t`."""
    rows, since = film.last if rows is None else rows, film.rules.before[0]
    t = film.t[rows] if t is None else t
    out: Numbers = {}
    for name in ("lean", "nod"):
        real = float(getattr(film.stand, name)[rows].mean())
        made = run.mean(getattr(run.stand, name), t)
        out |= {f"{name}_deg": made, f"{name}_film_deg": real, f"{name}_off_deg": abs(made - real)}
    real = float(film.stand.turn[rows].mean() - film.stand.turn[since])
    made = run.mean(run.stand.turn, t) - run.mean(run.stand.turn, film.t[[since]])
    out |= {"turn_deg": made, "turn_film_deg": real, "turn_off_deg": abs(made - real)}
    out["aside_px"] = abs(run.mean(run.stand.place[:, 0], t) - float(film.stand.place[rows, 0].mean()))
    return out


def force_curve(run: Run, mass: float) -> Numbers:
    """How the pillow's force on the weight grows on the last centimetres, over its force at the end, and how far that lies outside of
    what the strap's width allows in the film."""
    rules, rollout = run.film.rules, run.rollout
    out: Numbers = {"force_curve_off": None}
    if not rules.above_end_m or run.look.rope is None or run.touch is None:
        return out
    step = float(rollout.t[1] - rollout.t[0])
    height = rollout.pos[run.look.weight][:, 2]
    over = 2 * round(0.05 / step) + 1
    rope = run.look.rope
    along = rollout.rope_top[rope] - rollout.rope_low[rope]
    lifted = rollout.rope_pull[rope] * along[:, 2] / np.linalg.norm(along, axis=1)
    lifted = savgol_filter(lifted, over, 0)
    force = mass * (G + savgol_filter(height, over, 2, deriv=2, delta=step)) - lifted
    at_end = run.film.t[run.film.last]
    last, bottom = (float(np.interp(at_end, rollout.t, x).mean()) for x in (force, height))
    off = []
    for above, (low, high) in zip(rules.above_end_m, rules.force_band):
        k = int(np.argmax((rollout.t >= run.touch) & (height <= bottom + above)))
        share = float(force[k] / last)
        out[f"force_share_{1e3 * above:.0f}mm_above"] = share
        off.append(max(low - share, share - high, 0.0))
    return out | {"force_at_end_n": last, "force_curve_off": max(off)}


def force_beside(numbers: Numbers, film: list[float], rules: Rules) -> Numbers:
    """The simulated force curve beside a later reading of the film's, which the frozen bands do not know."""
    names = [f"force_share_{1e3 * above:.0f}mm_above" for above in rules.above_end_m]
    if not names or any(numbers.get(n) is None for n in names) or len(film) != len(names):
        return {}
    outside = [max(low - f, f - high, 0.0) for f, (low, high) in zip(film, rules.force_band)]
    return {f"{n}_film": f for n, f in zip(names, film)} | {
        "force_off_film": max(abs(numbers[n] - f) for n, f in zip(names, film)),
        "force_film_outside_band": max(outside),
    }


def pauses(film: Film) -> Numbers:
    """How much of its rise the film's cord makes while the weight stands still after its fast way down: so much of it is no
    question of depth."""
    k, rise, frames = film.rules.fit_until, 0.0, 0
    while k < len(film.t):
        end = k + 1
        while end < len(film.t) and np.ptp(film.sunk[k : end + 1]) <= STANDS:
            end += 1
        if end - k >= PAUSE:
            rise += float(np.nanmean(film.state([k]).cord - film.state([end - 1]).cord))
            frames += end - k
        k = end
    whole = float(np.nanmean(film.start.cord - film.moments["end"][1].cord))
    return {"ahead_pause_frames": float(frames), "ahead_pause_rise_share": rise / whole}


def needed_share(film: Film, runs: list[Run]) -> float | None:
    """The share of the weight that the strap has to carry at the end for the sinking to be the film's."""
    known = [r for r in runs if r.share is not None and abs(r.at_end(np.hypot(r.stand.lean, r.stand.nod))) <= TOPPLED]
    known = sorted({r.share: r.depth for r in known}.items())
    if len(known) < 2:
        return None
    share, depth = (np.array(x) for x in zip(*known))
    k = int(np.clip(np.searchsorted(-depth, -film.depth) - 1, 0, len(known) - 2))
    slope = (depth[k + 1] - depth[k]) / (share[k + 1] - share[k])
    return float(share[k] + (film.depth - depth[k]) / slope) if slope < 0 else None


# --- is it sound -----------------------------------------------------------------------------------

_GRID = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6  # 28 points of a triangle


def overlap(
    rollout: Rollout,
    assets: Assets,
    cells: dict[str, np.ndarray],
    support: list[list[float]],
    cloth: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """(S,) m, the deepest that the outer surface of a soft thing lies in a rigid one, under the table or in another soft thing, in
    every recorded shape. A thing with a loose cover has two surfaces, the filling's and that of its `cloth` (its triangles), and
    neither may. Of a skin that an engine solves vertex by vertex the vertices are asked, which lie close together."""
    deep = np.zeros(len(rollout.soft_t))
    rigid = {a.id: [Piece(p) for p in solids(assets, a)] for a in assets.items if a.id in rollout.pos and a.collision}
    outer = {i: mesh.surface(cells[i]) for i in rollout.soft}
    faces = {"soft": outer, "cover": cloth or {}}
    skins = [(i, x, faces[name][i] if name in faces else None) for i, name, x in soft_tables(rollout)]
    for k, t in enumerate(rollout.soft_t):
        poses = {i: rollout.at(i, float(t)) for i in rigid}
        shapes = {i: x[k].astype(float) for i, x in rollout.soft.items()}
        for i, places, triangles in skins:
            x = places[k].astype(float)
            on_table = _within(x[:, :2], support)
            deep[k] = max(deep[k], -x[on_table, 2].min(initial=0.0))
            corners = x[:, None] if triangles is None else x[triangles]
            middle = corners.mean(1)
            size = np.linalg.norm(corners - middle[:, None], axis=-1).max(1)
            for j, pieces in rigid.items():
                pos, quat = poses[j]
                there = [(v - pos) @ geom.quat_to_mat(quat) for v in (corners, middle)]
                deep[k] = max(deep[k], _inside(*there, size, pieces))
            for j, nodes in shapes.items():
                if j != i:
                    deep[k] = max(deep[k], _inside_soft(corners, nodes, cells[j], nodes[outer[j]]))
    return deep


def _points(corners: np.ndarray) -> np.ndarray:
    """(P, 3) evenly spaced points of triangles (T, 3, 3); of single places (T, 1, 3) these."""
    if corners.shape[1] == 1:
        return corners[:, 0]
    return np.einsum("bk,tkd->tbd", _GRID, corners).reshape(-1, 3)


def _within(xy: np.ndarray, outline: list[list[float]]) -> np.ndarray:
    """Which places lie over the table top; without an outline all."""
    corners = np.asarray(outline, float).reshape(-1, 2)
    ahead_of = np.roll(corners, -1, 0) - corners
    cross = ahead_of[:, 0] * (xy[:, None, 1] - corners[:, 1]) - ahead_of[:, 1] * (xy[:, None, 0] - corners[:, 0])
    return (cross >= 0).all(1)


class Piece:
    """A convex piece of a rigid thing, in the thing's own frame."""

    def __init__(self, corners: np.ndarray) -> None:
        hull = ConvexHull(corners)
        self.planes, self.middles = hull.equations, cKDTree(corners[hull.simplices].mean(1))
        self.near = min(24, len(self.planes))
        self.centre = corners.mean(0)
        self.radius = float(np.linalg.norm(corners - self.centre, axis=1).max())

    def outside(self, points: np.ndarray) -> np.ndarray:
        """(P,) m from its surface, below 0 inside: by the planes of the facets next to each point, because a round body has
        thousands of them."""
        planes = self.planes[self.middles.query(points, self.near)[1]]
        return ((planes[..., :3] * points[:, None]).sum(-1) + planes[..., 3]).max(1)


def _inside(corners: np.ndarray, middle: np.ndarray, size: np.ndarray, pieces: list[Piece]) -> float:
    """m, how deep the points of some triangles lie in convex pieces."""
    deep = 0.0
    for piece in pieces:
        near = np.flatnonzero(np.linalg.norm(middle - piece.centre, axis=1) < piece.radius + size)
        if len(near):
            near = near[piece.outside(middle[near]) < size[near]]  # the others cannot reach into it
        if len(near):
            deep = max(deep, float(-piece.outside(_points(corners[near])).min()))
    return deep


def _inside_soft(corners: np.ndarray, nodes: np.ndarray, cells: np.ndarray, outer: np.ndarray) -> float:
    """m, how deep the points of some triangles lie in a body of tetrahedra: their distance to its surface."""
    points = _points(corners)
    low, high = nodes.min(0), nodes.max(0)
    points = points[((points > low) & (points < high)).all(1)]
    if not len(points):
        return 0.0
    body = nodes[cells]
    _, near = cKDTree(body.mean(1)).query(points, min(12, len(body)))
    first = body[near][..., 0, :]
    edges = np.moveaxis(body[near][..., 1:, :] - first[..., None, :], -1, -2)
    share = np.linalg.solve(edges, (points[:, None] - first)[..., None])[..., 0]
    held = ((share >= 0).all(-1) & (share.sum(-1) <= 1)).any(1)
    skin = cKDTree(_points(outer))
    return float(skin.query(points[held])[0].max(initial=0.0))


def escaped(rollout: Rollout, scene: Scene, shapes: int = 12) -> float | None:
    """m, how far the filling sticks out of its loose cover in some shapes over the whole run. Nobody sees it, because the cloth is drawn,
    but then the cloth does not hold what it seems to hold. None: no cover is loose."""
    worst = None
    for i, cloth in rollout.cover.items():
        skin, faces, worst = np.unique(mesh.surface(scene.cells[i])), scene.cover_faces[i], worst or 0.0
        for k in np.unique(np.linspace(0, len(cloth) - 1, shapes).astype(int)):
            places, nodes = rollout.soft[i][k][skin].astype(float), cloth[k].astype(float)
            corners, outwards = nodes[faces], np.zeros_like(nodes)
            across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            np.add.at(outwards, faces.ravel(), np.repeat(across, 3, 0))
            near = cKDTree(nodes).query(places)[1]
            places = places[
                ((places - nodes[near]) * outwards[near]).sum(1) > 0
            ]  # the others lie behind the nearest node
            if len(places) and not (held := _held(places, corners)).all():
                places = places[~held]
                there = mesh.carry(nodes, *mesh.lay(places, nodes, faces))
                worst = max(worst, float(np.linalg.norm(there - places, axis=1).max()))
    return worst


def _held(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """(P,) bool: whether points lie inside of a closed sheet of triangles (T, 3, 3): the solid angle under which they see it."""
    turns = []
    for some in np.array_split(points, len(points) // 64 + 1):
        a, b, c = np.moveaxis(corners[None] - some[:, None, None], 2, 0)
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
        volume = (a * np.cross(b, c)).sum(-1)
        flat = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        turns.append(2 * np.arctan2(volume, flat).sum(1) / (4 * np.pi))
    return np.concatenate(turns) > 0.5


def longest_ms(deep: np.ndarray, limit: float, t: np.ndarray) -> float:
    """ms for which it stays deeper than the limit, every recorded shape counted for its share of the clock."""
    over = np.concatenate([[False], deep > limit, [False]])
    runs = np.diff(np.flatnonzero(np.diff(over.astype(int))))[::2]
    return float(runs.max(initial=0) * (t[1] - t[0]) * 1e3)


def sound(rollout: Rollout, assets: Assets, scene: Scene, rules: Rules, until: float | None = None) -> Numbers:
    """What needs no film: nothing lies in another thing, and no cell is turned inside out. With `until`, a clip time, also what had
    happened by then, as `fit/...`."""
    deep = overlap(rollout, assets, scene.cells, scene.support, scene.cover_faces)
    small = np.concatenate([mesh.sizes(x, scene.cells[i]) for i, x in rollout.soft.items()], axis=-1)

    def by(end: float) -> Numbers:
        shapes, steps = rollout.soft_t <= end, rollout.t <= end
        turned = int((small[shapes].min(0) <= 0).sum()) + (rollout.squeeze[steps].min() <= 0)
        return {
            "overlap_above_2mm_ms": longest_ms(deep[shapes], rules.overlap_m, rollout.soft_t),
            "cells_inside_out": float(turned),
        }

    out = by(np.inf) | {
        "overlap_max_mm": 1e3 * float(deep.max()),
        "smallest_cell_share": float(rollout.squeeze.min()),
    }
    if (out_of_cover := escaped(rollout, scene)) is not None:
        out["filling_outside_cover_mm"] = 1e3 * out_of_cover
    return out | ({} if until is None else {f"fit/{name}": value for name, value in by(until).items()})


# --- everything together ---------------------------------------------------------------------------


class Scorer:
    """The film, and everything that is asked of a run against it."""

    def __init__(self, film: Film, look: Look, tracks: Tracks | None, skin: np.ndarray | None) -> None:
        """`skin`: the drawn vertices of the thing in the world, before anything moves."""
        self.film, self.look = film, look
        self.use = self.far = None
        if tracks is not None and film.start.points is not None and skin is not None:
            bound = look.tie(tracks)
            first = film.start.points
            cord = np.stack([np.arange(film.columns) + 0.5, film.start.cord], 1)
            cord = _px(cord[np.isfinite(cord).all(1)], film.camera)
            use = bound & np.isfinite(first).all(1)
            use[use] = cKDTree(cord).query(first[use])[0] > FREE
            use &= first[:, 0] < film.columns * WIDTH / film.camera.size[0]
            places = mesh.carry(skin, *look.ties)
            self.use, self._places = use, places

    def far_from(self, run: Run) -> np.ndarray:
        """Which of the points used start further from the weight's axis than the rules say."""
        axis = run.rollout.at(self.look.weight, run.touch or float(run.rollout.t[0]))[0]
        return self.use & (np.linalg.norm(self._places[:, :2] - axis[:2], axis=1) > self.film.rules.far_m)

    def shapes(self, run: Run) -> Numbers:
        """Everything that is compared at equal depth, and how the weight stands at the end."""
        out, squares = lines(self.film, run), None
        for name in ("front", "front_far"):
            out |= {f"{name}_off_share": None}
        if self.use is not None:
            found, squares = front(self.film, run, self.use, self.film.rules.squares_least, "front")
            out |= found | front(self.film, run, self.far_from(run), 20, "front_far")[0]
        return out | rim(self.film, run) | ahead(self.film, run, squares) | stands(self.film, run)

    def early(self, run: Run) -> Numbers:
        """The lines as far as the frames up to `fit_until` answer them, which are those that somebody may choose by: shapes and
        stand at the depth that the film has in them, the way on the film's clock. What needs the end is not here."""
        film, last = self.film, self.film.rules.fit_until
        names = [n for n, (frames, _, _) in film.moments.items() if frames.max() <= last]
        rows = np.arange(last - len(film.last) + 1, last + 1)
        out, t = lines(film, run, names), run.when("fit")
        for name, use, least in (("front", self.use, film.rules.squares_least), ("front_far", None, 20)):
            if self.use is not None:
                out |= front(film, run, self.far_from(run) if use is None else use, least, name, names)[0]
        if t is not None:
            out |= stands(film, run, rows, t + film.t[rows] - film.t[last])
        after = np.arange(int(np.ceil(film.contact)), last + 1)
        out["way_rms_share"] = float(np.sqrt(np.mean(way(film, run, after) ** 2)) / film.sunk[last])
        out["sinking_off_share"] = abs(
            float((way(film, run, rows) + film.sunk[rows]).mean() / film.sunk[rows].mean()) - 1
        )
        return {name: value for name, value in out.items() if name.count("_px_") + name.count("_share_") == 0}


def who(rollout: Rollout, scene: Scene | None, thing: str) -> tuple[str, str, str | None]:
    """The weight, the soft thing under it, and the rope that holds the weight."""
    met = [(c["t"], {c["a"], c["b"]}) for c in rollout.contacts]
    met = sorted(
        (t, i, j) for t, pair in met for i in pair for j in pair - {i} if i in rollout.pos and j in rollout.soft
    )
    met = [m for m in met if thing in ("", m[2])]
    ropes = {r.body: r.id for r in scene.ropes} if scene is not None else {}
    held = [i for i in ropes if i in rollout.pos]
    if not met and not (held and rollout.soft):
        raise Refused("nothing_to_measure", "no rigid thing touches a soft one, and none hangs on a rope")
    weight = held[0] if held else met[0][1]
    under = next((j for _, i, j in met if i == weight), thing or next(iter(rollout.soft)))
    return weight, under, ropes.get(weight, next(iter(rollout.rope_pull), None))


def with_hand(
    film: Film, runs: Callable[[list[float]], list[Run | None]], let_go: list[float], further: list[float] | None = None
) -> tuple[float | None, Run | None, list[Run]]:
    """The share that the strap has to carry at the end, the run in which it does, and the runs in between: `runs` simulates with
    these shares below which the hand stops. The needed share is read off the runs with `let_go`; `further` ones only shorten the
    search for the run."""
    tried = {s: r for s, r in zip(let_go, runs(let_go)) if r is not None}
    share = needed_share(film, list(tried.values()))
    if share is None:
        return None, None, list(tried.values())
    if further:
        tried |= {s: r for s, r in zip(further, runs(further)) if r is not None}
    for _ in range(3):
        best = min(tried.values(), key=lambda r: abs(r.depth - film.depth))
        if abs(best.depth / film.depth - 1) <= SAME_DEPTH:
            break
        again = _guess({s: r.depth for s, r in tried.items()}, film.depth)
        again = None if again is None else float(np.clip(again, 0, film.rules.let_go_most))
        if again is None or any(abs(again - s) < 1e-4 for s in tried):
            break
        made = runs([again])[0]
        if made is None:
            break
        tried[again] = made
    return share, min(tried.values(), key=lambda r: abs(r.depth - film.depth)), list(tried.values())


def _guess(tried: dict[float, float], wanted: float) -> float | None:
    """share -> depth: the share that should give the wanted depth. Between two runs that enclose it by a parabola through the three
    nearest, because the depth falls faster the more the strap carries; otherwise by a straight line."""
    depths, shares = (np.array(x) for x in zip(*sorted((d, s) for s, d in tried.items())))
    if len(np.unique(depths)) < 2:
        return None
    k = int(np.clip(np.searchsorted(depths, wanted) - 1, 0, len(depths) - 2))
    if len(depths) > 2 and depths[k] < wanted < depths[k + 1]:
        near = np.argsort(np.abs(depths - wanted))[:3]
        low, high = np.sort(shares[k : k + 2])
        found = np.roots(np.polyfit(shares[near], depths[near] - wanted, 2))
        found = found[np.isreal(found)].real
        found = found[(found > low) & (found < high)]
        if len(found) == 1:
            return float(found[0])
    return float(shares[k] + (shares[k + 1] - shares[k]) / (depths[k + 1] - depths[k]) * (wanted - depths[k]))


def breaks(lines_: list[dict], numbers: Numbers) -> list[str]:
    """The names of the lines that these numbers do not keep, of those that were measured or could not be."""
    out = []
    for line in lines_:
        name = line["metric"].partition("/")[2]
        if name in numbers and not (numbers[name] is not None and gates.KEPT[line["op"]](numbers[name], line["limit"])):
            out.append(name)
    return out


def who_may_know(lines_: list[dict], numbers: Numbers, until: int) -> str:
    """Which of the broken lines the frames that a fit may see show already (`fit/...`), because only those may lead to a change."""
    before = {"before_contact_px", "contact_off_frames"}  # they look at nothing later
    shown: dict[str, list[str]] = {"break in them too": [], "are kept in them": [], "need the end": []}
    for line in lines_:
        name = line["metric"].partition("/")[2]
        if not breaks([line], numbers) or numbers[name] is None:
            continue
        value = numbers.get(name if name in before else f"fit/{name}")
        kind = (
            "need the end"
            if value is None
            else "break in them too"
            if breaks([line], {name: value})
            else "are kept in them"
        )
        shown[kind].append(name if value is None else f"{name} {value:.3g} ({line['op']} {line['limit']:g})")
    return f"broken lines, asked of the frames up to {until} alone: " + "; ".join(
        f"{kind}: {', '.join(names) or 'none'}" for kind, names in shown.items()
    )


def scaled(scene: Scene, values: dict[str, float], stiffness: float = 1.0, cover: float = 1.0) -> dict[str, float]:
    """A candidate for the engine with other stiffness of filling and cover, for every material of the scene's soft things."""
    out = {}
    for material in {s.material for s in scene.soft.values()}:
        for what, factor in (("young", stiffness), ("cover", stiffness * cover), ("cover_shear", stiffness * cover)):
            name = f"/materials/{material}:{what}"
            if name in values:
                out[name] = values[name] * factor
    return out


def sheet(film: Film, run: Run) -> np.ndarray:
    """The film at each moment, with the outline and the cord of both: the film's white and blue, the simulation's red and green."""
    import cv2

    panes = []
    for name, (frames, real, _) in film.moments.items():
        pane = film.clip.read(int(frames[-1]), int(frames[-1]) + 1)[0][:, : film.columns].copy()
        for state, outline, cord in (
            (real, (255, 255, 255), (80, 160, 255)),
            (run.moments[name], (255, 40, 40), (60, 220, 60)),
        ):
            if state is not None:
                x, y = border(state.mask).astype(int).T
                pane[y, x] = outline
                known = np.flatnonzero(np.isfinite(state.cord))
                pane[state.cord[known].astype(int), known] = cord
        said = f"{name}: frame {int(frames[-1])}" + ("" if run.moments[name] else ", the simulation never gets here")
        cv2.putText(pane, said, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        panes.append(pane[film.camera.size[1] // 4 :] if name != "fit" else None)
    return np.concatenate([p for p in panes if p is not None], 1)


def said(film: Film, drawn_run: Run, matched: Run, metrics: Numbers) -> list[str]:
    """The findings in words, for people."""

    def of(name: str, unit: str = "") -> str:
        value = metrics.get(name)
        return "not measured" if value is None else f"{value:.3g}{unit}"

    out = [
        f"the film's weight touches in frame {film.contact:.1f} and sinks by {film.depth:.1f} px of a picture 640 wide",
        f"the drawn run sinks by {drawn_run.depth:.1f} px. The strap carries a share at the end that nobody measured: this is "
        + "no prediction, and neither depth nor strap count as checked",
        f"shapes are compared in a run that sinks by {matched.depth:.1f} px, at equal depth"
        if matched is not drawn_run
        else "shapes are read in the drawn run itself, whenever it is as deep as the film. When it ends deeper, its end is one on the way down",
    ]
    for name in (n for n in film.moments if n != "fit"):
        frames, _, depth = film.moments[name]
        out.append(
            f"{name}, frame {int(frames[-1])}, {depth:.1f} px deep: front has moved {of(f'front_moved_px_{name}', ' px')} and is off by "
            f"{of(f'front_off_px_{name}', ' px')}; cord off by {of(f'piping_median_px_{name}')} / {of(f'piping_p95_px_{name}')} px, outline by "
            f"{of(f'outline_median_px_{name}')} / {of(f'outline_p95_px_{name}')} px (median / 95 %); the cloth in front of the weight stands "
            f"{of(f'rim_higher_px_{name}')} px higher than in the film"
        )
    out.append(
        f"rise of the cord done at the depth of frame {film.rules.fit_until}: film {of('ahead_rise_film')}, simulation "
        f"{of('ahead_rise_simulated')}. The film's cord makes {of('ahead_pause_rise_share')} of its rise while the weight stands still, which no "
        "comparison at equal depth can ask for"
    )
    if film.rules.force_band:
        out.append(
            "force of the pillow: each of the three bands holds 90 % of what the film allows, so a true pillow breaks that line in 10 % of the cases "
            "if the three are off together and in 27 % if each is off by itself. A later reading of the film lies outside of them by "
            f"{of('force_film_outside_band')} itself; from that reading the simulation is off by {of('force_off_film')} at most"
        )
    return out
