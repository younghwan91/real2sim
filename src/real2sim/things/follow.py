"""A thing in every frame that shows it, from the frames in which it lies still, or from any frame when it is a ball.

From one frame to the next a thing goes on as it went, or falls, or a blow stops it: from each of these places its hull is moved until it has the
outline of the mask, which finds it from many pixels away, and then the edges in the light say exactly where it is. What came from both ends of the clip is
compared frame by frame. Then every frame is looked at again with what the frames around it say about its place and its speed: a rolling
shutter needs the speed, and a picture does not show every direction.

What rolls or slides on the table touches it. A thing that was found at the height of the table for a while is held there, because its height tells
how far away it is far better than its size does.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from ..contract import Masks, Poses, Refused, geom
from ..register.fit import moved, solve
from ..register.start import WAYS, Outline, outline
from ..track.chain import Belief, Motion, expect
from ..track.outline import Film, Pose, Sight, look
from ..track.rim import Look
from .bundle import apart, touching
from .first import WITNESSES, breadth, far_from_table, reach
from .kinds import Body, rests

LEAST = 60  # px of a mask below which a thing counts as not seen
SCRAP = 0.15  # share of its largest masks below which it counts as not seen either
COVERS = 0.02  # share of a mask: something that lies in its convex hull with more than this covers a part of the thing
# Lengths are shares of the distance from the camera to the table, `first.far_from_table`, because a picture knows no metres
# How far from where it was expected the outline of the mask may take a thing, and turn it, in rad; and the same when nothing is known
LOOSE, ANYWHERE = np.repeat([0.07, 0.6], 3), np.repeat([0.3, 2.0], 3)
TILTS = np.radians([0, 35, -35])  # out of the ways in which a thing lies level
BELOW = 0.003  # sigma, for what would lie below the table
SINKS = np.array([0, 0, -geom.GRAVITY])
# From so many times the usual misfit, and so many px^2 more, a frame is looked at more closely
WORSE = 1.3, 0.05
LOST = 1.0  # px^2, from which on nothing is left of what was known of its turn
SIDES = 3  # of the turns that fit the outline of a mask best, so many are looked at in the light
SWEEPS = 2
STEPS = 2  # with every reach
USUAL = 0.1  # px^2, by which edges are off when all is well: the more they are off, the less a frame counts
HEARSAY = 0.5  # px^2, what the frames around it may say against a pose at most
POOR = 0.2  # px^2, from which on a thing is looked for in other turns as well
OTHERWISE = np.radians(25) * np.concatenate([np.eye(3), -np.eye(3)])  # by which these differ from the likeliest one
QUICK = np.repeat([0.07, 1.0], 3)  # 1/s, rad/s: how well a speed is known that the poses before and after a frame tell
TURNED = np.radians(10)  # two poses that are turned by less lead to the same answer
SLIDES = 5e-4  # sigma, how well a moving thing touches the table
SUNK = 0.01  # how far above or below the table a thing seems to lie when its size or the camera are a little wrong
FEWEST = 4  # frames of a free way that tell a speed
BENT = 0.005  # by which the height of a falling thing may differ from its parabola
LONG = 7  # frames for which a thing has to be at the height of the table
LEVELLY = 0.1  # 1/s, by which it may rise meanwhile
# by which it may leave a smooth way in the picture meanwhile: real tennis balls that roll do so by 0.002, drawn ones that hop by 0.0065
HOPS = 0.004


@dataclass
class Place:
    """A thing in one frame."""

    pose: Pose
    speed: np.ndarray  # (6,) m/s and rad/s
    info: np.ndarray  # (12, 12) what the frame says of pose and speed
    known: np.ndarray  # (6, 6) of the pose, when the speed is as well known as it was
    misfit: float  # px^2, mean over its outline
    coverage: float  # share of the outline that may be seen and was found

    @property
    def motion(self) -> Motion:
        return Motion(self.speed[:3], spin=self.speed[3:])

    @property
    def belief(self) -> Belief:
        return Belief(self.pose, self.motion, self.info)


@dataclass(frozen=True)
class Track:
    """The poses of a thing in the frames `rows` that show it."""

    rows: np.ndarray
    t: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    info: np.ndarray

    @staticmethod
    def of(poses: Poses, i: str, first: int = 0) -> Track:
        rows = np.flatnonzero(np.isfinite(poses.pos[i][:, 0]) & (poses.frames >= first))
        return Track(rows, poses.t[rows], poses.pos[i][rows], poses.quat[i][rows], poses.info[i][rows])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, some: slice) -> Track:
        return Track(*(x[some] for x in vars(self).values()))

    def at(self, k: int) -> Pose:
        return self.pos[k], self.quat[k]

    def speed(self) -> np.ndarray:
        """(N, 6) m/s and rad/s, between the poses before and after each one."""
        k = np.arange(len(self))
        a, b = np.maximum(k - 2, 0), np.minimum(k + 2, len(self) - 1)
        turn = geom.quat_to_rotvec(geom.quat_mul(self.quat[b], geom.quat_conj(self.quat[a])))
        return np.concatenate([self.pos[b] - self.pos[a], turn], 1) / np.maximum(self.t[b] - self.t[a], 1e-9)[:, None]


class Follower:
    """One thing in the frames of a film. `driven`: something outside moves it, evenly, so that no other side of it will ever be up."""

    def __init__(self, film: Film, thing: str, body: Body, shape: Look, driven: bool = False) -> None:
        self.film, self.thing, self.body, self.shape = film, thing, body, shape
        self.driven, self.one_side = driven, driven or body.kind == "sphere"
        self.outlines: dict[int, Outline | None] = {}

    @property
    def far(self) -> float:
        """m, with which all shares of the distance are to be multiplied."""
        return far_from_table(self.film.camera)

    @property
    def metres(self) -> np.ndarray:
        """(6,) the same for three shares and three angles."""
        return np.repeat([self.far, 1.0], 3)

    def outline(self, f: int) -> Outline | None:
        """Of the mask; None where the thing is not seen."""
        if f not in self.outlines:
            others = [self.film.mask(o, f) for o in self.film.masks.ids() if o != self.thing]
            self.outlines[f] = visible(self.film.mask(self.thing, f), others)
        return self.outlines[f]

    def near(self, f: int, guess: Pose, loose: np.ndarray = LOOSE) -> tuple[Pose, float]:
        """The pose in frame f by the outline of its mask, from a guess that is right within `loose`, and what is left, in sigmas."""
        points, radius = self.body.hull()
        seen, camera = self.outline(f), self.film.camera

        def misfit(d: np.ndarray) -> np.ndarray:
            pos, quat = moved(*guess, d)
            world = points @ geom.quat_to_mat(quat).T + pos
            off = reach(world, radius, camera) - seen.reach
            off = np.where(seen.closed, np.minimum(off, 0), off) * np.sqrt(WITNESSES / len(WAYS))
            return np.r_[off, d / (loose * self.metres), min(world[:, 2].min() - radius, 0) / (BELOW * self.far)]

        scale = np.minimum(loose, LOOSE) * self.metres / 3
        found = least_squares(misfit, np.zeros(6), x_scale=scale, loss="soft_l1", f_scale=1.0, max_nfev=12)
        return moved(*guess, found.x), float(found.cost)

    def find(self, f: int) -> Place:
        """In frame f, where nobody has said where it is or how it is turned. Of poses that show the same outline the one counts that lies
        lowest without going into the table."""
        seen, camera = self.outline(f), self.film.camera
        far = camera.K[0, 0] * breadth(self.body) / (2 * seen.reach.mean())
        place = camera.T()[:3, 3] + self._way_to(f) * far
        turns = [(0.0, 0.0)] if self.one_side else list(itertools.product(TILTS, np.arange(8) * np.pi / 4))
        turned = lambda tilt, yaw: geom.quat_mul(geom.rotvec_to_quat([0, 0, yaw]), geom.rotvec_to_quat([0, tilt, 0]))
        guesses = [(place, geom.quat_mul(turned(*turn), rest)) for turn in turns for rest in rests(self.body.kind)]
        tried = sorted((self.near(f, guess, ANYWHERE) for guess in guesses), key=lambda one: one[1])
        kept: list[Pose] = []
        for pose, _ in tried:
            if len(kept) < 5 and all(geom.quat_angle(pose[1], other[1]) > TURNED for other in kept):
                kept.append(pose)
        looked = [self.look(f, pose, np.zeros(6), (5.0, 2.5, 2.5)) for pose in kept]
        least = min(place.misfit for place in looked)
        alike = [place for place in looked if place.misfit < WORSE[0] * least + WORSE[1]]
        return min(alike, key=lambda place: abs(self.lowest(place.pose)))

    def lowest(self, pose: Pose) -> float:
        """m above the table."""
        points, radius = self.body.hull()
        return float(pose[0][2] + (points @ geom.quat_to_mat(pose[1])[2]).min() - radius)

    def look(self, f: int, pose: Pose, speed: np.ndarray, reach: Sequence[float] = (4.0, 2.5), **more) -> Place:
        """The pose that meets the edges of frame f, from one that is right within some px, at this speed. `more`: `around`, what the frames around
        it say, and then the speed is looked for as well; `floor`: m, the height of the level place that it touches; `change`: see `outline.fit`;
        `steps` with each reach, 0 to leave it where it is."""
        around, floor, change = (more.get(name) for name in ("around", "floor", "change"))
        for distance in (r for r in reach for _ in range(more.get("steps", STEPS))):
            table = self._table(self.sight(f, pose, speed, distance, change), pose, floor)
            if around is None:
                rows, *rest = table
                delta = np.r_[solve(rows[:, :6], *rest)[0], np.zeros(6)]
            else:
                state = pose, Motion(speed[:3], spin=speed[3:])
                delta = solve(*table, prior=(around.share(*state) * around.info, around.gap(*state)))[0]
            pose, speed = moved(*pose, delta[:6]), speed + delta[6:]
        seen = self.sight(f, pose, speed, reach[-1], change)
        rows, _, weight = self._table(seen, pose, floor)
        misfit = apart(seen)
        info = rows.T @ (rows * weight[:, None]) * min(1.0, USUAL / misfit)
        known = info.copy()
        known[6:, 6:] += np.diag(1 / (QUICK * self.metres) ** 2) if around is None else around.info[6:, 6:]
        known = known[:6, :6] - known[:6, 6:] @ np.linalg.solve(known[6:, 6:], known[6:, :6])
        return Place(pose, speed, info, known, misfit, float(seen.found.ok.mean()) if len(seen.lines) else 0.0)

    def sight(self, f: int, pose: Pose, speed: np.ndarray, reach: float, change: np.ndarray | None = None) -> Sight:
        """Its edges in frame f beside where they are at this pose. What no outline can show is taken from the rows of its system."""
        seen = look(self.film, self.thing, self.shape, f, pose, speed, reach, by="both", change=change)
        if seen.system is not None:
            rows, *rest = seen.system
            shown = np.eye(6)
            shown[3:, 3:] = self.body.shown(pose[1])
            seen.system = rows @ shown, *rest
        return seen

    def _table(self, seen: Sight, pose: Pose, floor: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows (N, 12) for pose and speed, residual and weight: of the edges, which are seen the later the lower they are, and of the touch."""
        rows, residual, weight = np.zeros((0, 6)), np.zeros(0), np.zeros(0)
        late = self.film.late(seen.lines.pixel)
        if seen.system is not None:
            rows, residual, weight = seen.system
        rows = np.concatenate([rows, rows * late[: len(rows), None]], 1)
        if floor is not None:
            _, more, high, firm = touching(self.body, pose, floor, SLIDES * self.far)
            rows = np.concatenate([rows, np.pad(more, ((0, 0), (0, 6)))])
            residual, weight = np.r_[residual, high], np.r_[weight, firm]
        return rows, residual, weight

    def along(self, places: Mapping[int, Pose], frames: range) -> dict[int, Place]:
        """Follows it through `frames`, up or down, from the two frames before the first of them."""
        poses, found, dt, usual = dict(places), {}, self.film.dt * frames.step, 0.1
        for f in frames:
            one, two = poses[f - frames.step], poses.get(f - 2 * frames.step)
            ahead = moved(*one, _step(two, one)) if two else one
            if self.outline(f) is None:
                poses[f] = ahead
                continue
            if self.film.same(f, f - frames.step) and f - frames.step in found:
                found[f], poses[f] = found[f - frames.step], one
                continue
            speed = lambda pose, one=one: _step(one, pose) / dt
            found[f] = self.look(f, ahead, speed(ahead), (6.0, 2.5))
            if found[f].misfit > WORSE[0] * usual + WORSE[1]:  # something has happened to it since the last frame
                falls = ahead[0] + SINKS * dt**2, ahead[1]
                tries = sorted((self.near(f, guess) for guess in (ahead, falls, one)), key=lambda one: one[1])
                looked = [found[f], *(self.look(f, pose, speed(pose)) for pose in self._apart(tries))]
                found[f] = min(looked, key=lambda place: place.misfit)
            if found[f].misfit > LOST and not self.one_side:
                found[f] = min(found[f], *self._any_side_up(f, found[f].pose), key=lambda place: place.misfit)
            usual = 0.7 * usual + 0.3 * found[f].misfit
            poses[f] = found[f].pose
        return found

    def _any_side_up(self, f: int, about: Pose) -> list[Place]:
        """The best poses near a place whichever way the thing is turned there; nobody knows how fast it turns."""
        sides = (geom.quat_mul(about[1], turn) for turn in self.body.turns())
        tries = sorted((self.near(f, (about[0], quat), ANYWHERE) for quat in sides), key=lambda one: one[1])
        return [self.look(f, pose, np.zeros(6), (5.0, 2.5)) for pose, _ in tries[:SIDES]]

    def _apart(self, tries: list[tuple[Pose, float]]) -> list[Pose]:
        """The likeliest pose, and the next one that is turned otherwise."""
        first = tries[0][0]
        others = [] if self.one_side else [pose for pose, _ in tries[1:] if geom.quat_angle(pose[1], first[1]) > TURNED]
        return [first, *others[:1]]

    def again(
        self, places: Mapping[int, Place], sure: Mapping[int, Belief], floors: Mapping[int, float] | None = None
    ) -> dict[int, Place]:
        """Every frame once more, with what the frames around it say. `sure`: what is known of the thing in other frames. `floors`: m, the height
        of the level place that it touches in a frame."""
        beliefs = dict(sure) | {f: place.belief for f, place in places.items()}
        falling = self.falls({f: place.pose for f, place in places.items()})
        falling |= {f for f, one in sure.items() if one.motion.speed.any()}
        found, floors = {}, floors or {}
        poor = max(POOR, WORSE[0] * float(np.median([place.misfit for place in places.values()] or [0.0])) + WORSE[1])
        for f in sorted(places):
            around = expect(beliefs, f, self.film.dt, falling)
            speed = around.motion.speed
            more = {"around": around, "floor": floors.get(f), "change": np.r_[SINKS, 0, 0, 0] if f in falling else None}
            against = lambda one, around=around: 2 * around.cost(one.pose, one.motion) / WITNESSES
            cost = lambda one: one.misfit + min(against(one), HEARSAY)  # noqa: B023
            starts = self._apart([(places[f].pose, 0.0), (around.pose, 0.0)])
            looked = [self.look(f, pose, speed, (2.5, 2.5), **more) for pose in starts]
            best = min(
                looked if f in floors else [places[f], *looked], key=cost
            )  # off the floor the edges may fit better
            if best.misfit > poor and not self.one_side:  # smeared, or turned otherwise than anybody thinks
                turned = (geom.quat_mul(geom.rotvec_to_quat(turn), best.pose[1]) for turn in OTHERWISE)
                starts = [self.near(f, (best.pose[0], quat))[0] for quat in turned]
                best = min((best, *(self.look(f, pose, speed, (4.0, 2.5), **more) for pose in starts)), key=cost)
            found[f] = best
            beliefs[f] = best.belief
        return found

    def falls(self, poses: Mapping[int, Pose]) -> set[int]:
        """The frames in which nothing holds it: its height over five frames bends down as gravity wants it, or at least half as much."""
        found: set[int] = set()
        for f in poses:
            for some in (range(f - 2, f + 3), range(f, f + 5), range(f - 4, f + 1)):
                if all(k in poses for k in some):
                    bends = 2 * np.polyfit(np.array(some) * self.film.dt, self.heights(poses, some), 2)[0]
                    found |= {f} if bends < -geom.GRAVITY / 2 else set()
                    break
        return found

    def flights(self, poses: Mapping[int, Pose], unsure: float = 0.0) -> list[list[int]]:
        """Stretches of frames in which it falls. Those next to a blow do not lie on the parabola of the others. `unsure`: by which share the camera
        may put things too near or too far, so that they seem to fall faster or slower than they do."""
        falling, out = sorted(self.falls(poses)), []
        for _, some in itertools.groupby(enumerate(falling), key=lambda one: one[1] - one[0]):
            frames = [f for _, f in some]
            while len(frames) >= FEWEST:
                t = np.array(frames) * self.film.dt
                high = self.heights(poses, frames) + geom.GRAVITY * t**2 / 2
                off = np.abs(high - np.polyval(np.polyfit(t, high, 1), t))
                if off.max() < BENT * self.far + unsure * geom.GRAVITY * np.ptp(t) ** 2 / 12:
                    out.append(frames)
                    break
                frames = frames[1:] if off[0] > off[-1] else frames[:-1]
        return out

    def heights(self, poses: Mapping[int, Pose], some: Sequence[int]) -> np.ndarray:
        """m, how high the middle of its outline is in these frames, if it is as far away in all of them: a turn that was mistaken for another
        one makes a thing seem nearer or further than it is."""
        eye, far = self.film.camera.T()[:3, 3], np.median([poses[f][0][1] for f in some])
        ways = np.array([self._way_to(f) for f in some])
        return eye[2] + ways[:, 2] / ways[:, 1] * (far - eye[1])

    def _way_to(self, f: int) -> np.ndarray:
        """(3,) from the camera through the middle of its outline, 1 along the optical axis."""
        seen, K, across = self.outline(f), self.film.camera.K, len(WAYS) // 4
        middle = np.array([seen.reach[0] - seen.reach[2 * across], seen.reach[across] - seen.reach[3 * across]]) / 2
        return self.film.camera.T()[:3, :3] @ np.r_[(middle - K[:2, 2]) / K[0, 0], 1.0]


def without_scraps(masks: Masks) -> Masks:
    """A segmenter may hold on to some pixels where a thing is not there yet, such as a gleam in the pipe that it will come out of. Those masks are
    emptied."""
    bits = {}
    for i, packed in masks.bits.items():
        size = np.bitwise_count(packed).sum((1, 2), dtype=np.int64)
        scrap = size < SCRAP * np.quantile(size, 0.9)
        bits[i] = np.where(scrap[:, None, None], np.uint8(0), packed)
    return replace(masks, bits=bits)


def alike(misfit: float) -> float:
    """px^2, up to which another misfit is about as good."""
    return 1.5 * misfit + WORSE[1]


def visible(own: np.ndarray, others: Sequence[np.ndarray]) -> Outline | None:
    """The outline of a mask, None when that is too small. What covers a part of it may hide another part as far out as it goes itself, and there
    is no end to what lies beyond the picture's border."""
    if own.sum() < LEAST:
        return None
    try:
        seen = outline(own, np.any([np.zeros_like(own), *others], 0))
    except Refused:
        return None
    places = np.argwhere(own)[:, ::-1]
    inside = cv2.fillConvexPoly(np.zeros(own.shape, np.uint8), cv2.convexHull(places.astype(np.int32)), 1) > 0
    ends = {(-1, 0): places[:, 0].min(), (1, 0): own.shape[1] - 1 - places[:, 0].max()}
    ends |= {(0, -1): places[:, 1].min(), (0, 1): own.shape[0] - 1 - places[:, 1].max()}
    for way in (way for way, left in ends.items() if left < 2):
        seen.closed |= WAYS @ way > 1e-9
    for other in others:
        if (inside & other).sum() > COVERS * own.sum():
            seen.closed |= (np.argwhere(other)[:, ::-1] @ WAYS.T).max(0) > seen.reach
    return seen


def lying(follower: Follower, track: Track, off: float = SUNK) -> set[int]:
    """The frames in which a thing lies, slides or rolls on the table: with a side down it is about at that height for some time, does not rise or
    sink, and goes a smooth way through the picture. `off`: how much too high or too low the camera may put all things."""
    high = np.array([follower.lowest(track.at(k)) for k in range(len(track))])
    flat = np.array([follower.body.flat(quat) for quat in track.quat], bool)
    unsure, far = np.sqrt(np.linalg.inv(track.info + np.diag(np.full(6, 1e-2)))[:, 2, 2]), follower.far
    ways = track.pos - follower.film.camera.T()[:3, 3]
    found: set[int] = set()
    for k in range(len(track) - LONG + 1):
        some = slice(k, k + LONG)
        if track.rows[some][-1] - track.rows[k] > LONG + 1 or not flat[some].all():
            continue
        t, over = track.t[some] - track.t[k], high[some] / np.hypot(unsure[some], off * far)
        seen = (
            ways[some, 2] / ways[some, 1] * np.median(ways[some, 1])
        )  # m, how high it is if it is as far away in all frames
        hops = np.abs(seen - np.polyval(np.polyfit(t, seen, 2), t)).max()
        if np.mean(over**2) < 1.5 and hops < HOPS * far and abs(np.polyfit(t, high[some], 1)[0]) < LEVELLY * far:
            found |= set(track.rows[some].tolist())
    return found


def _step(one: Pose, two: Pose) -> np.ndarray:
    """(6,) m and rad from one pose to the other."""
    return np.r_[two[0] - one[0], geom.quat_to_rotvec(geom.quat_mul(two[1], geom.quat_conj(one[1])))]
