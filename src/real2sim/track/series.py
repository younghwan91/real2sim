"""From single frames to a motion: the empty background over time, the ways into the motion from both ends, sweeps."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from typing import Any

import cv2
import numpy as np

from ..contract import Camera, geom
from .chain import Belief, Motion, Pose, between, certain, expect, link, moved
from .film import Form
from .shot import Picture, Rules, Shot, Shutter, settle

LINEAR = geom.srgb_to_linear(np.arange(256) / 255).astype(np.float32)
EDGE = 3  # px; a mask that comes this near to the edge of the picture goes over it


@dataclass
class Track:
    """What is known of every body in every frame so far; nothing where it was not seen."""

    seen: dict[str, dict[int, Belief]]
    frames: int

    @staticmethod
    def empty(ids: list[str], frames: int) -> Track:
        return Track({i: {} for i in ids}, frames)

    def at(self, f: int) -> dict[str, Belief]:
        return {i: some[f] for i, some in self.seen.items() if f in some}

    def put(self, f: int, found: dict[str, Belief]) -> None:
        for i, some in self.seen.items():
            some.pop(f, None)
            if i in found:
                some[f] = found[i]

    def copy(self) -> Track:
        return Track({i: dict(some) for i, some in self.seen.items()}, self.frames)

    def rows(self, i: str) -> tuple[np.ndarray, np.ndarray]:
        """(F, 3) and (F, 4), NaN where there is nothing."""
        pos, quat = np.full((self.frames, 3), np.nan), np.full((self.frames, 4), np.nan)
        for f, one in self.seen[i].items():
            pos[f], quat[f] = one.pose
        return pos, quat


@dataclass
class Plates:
    """The background behind the moving things, seen at different times. The nearest time wins: light changes slowly."""

    middle: np.ndarray  # (P,) frame
    image: np.ndarray  # (P, H, W, 3) uint8
    known: np.ndarray  # (P, H, W) bool

    def at(self, f: float) -> tuple[np.ndarray, np.ndarray]:
        image, known = np.zeros_like(self.image[0]), np.zeros(self.image.shape[1:3], bool)
        for k in np.argsort(np.abs(self.middle - f), kind="stable"):
            new = self.known[k] & ~known
            image[new] = self.image[k][new]
            known |= new
        return image, known


def plates(
    frames: np.ndarray, covered: Callable[[int], np.ndarray], *, span: int = 40, step: int = 4, grow: int = 4
) -> Plates:
    """Median over spans of `span` frames of what `covered(f)` (H, W) leaves free."""
    around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
    middle, image, known = [], [], []
    for start in range(0, len(frames), span):
        pick = np.arange(start, min(start + span, len(frames)), step)
        if len(pick) < 3:
            continue
        hidden = np.stack([cv2.dilate(covered(f).astype(np.uint8), around) > 0 for f in pick])
        stack = np.sort(np.where(hidden[..., None], 0, frames[pick]).astype(np.uint8), axis=0)
        free = (~hidden).sum(0)
        rank = np.clip(len(pick) - 1 - (free - 1) // 2, 0, len(pick) - 1)  # hidden values are 0 and sorted first
        image.append(np.take_along_axis(stack, rank[None, ..., None], 0)[0])
        known.append(free >= 2)
        middle.append(pick.mean())
    return Plates(np.array(middle), np.stack(image), np.stack(known))


@dataclass
class Scene:
    """Everything that stays the same while a clip is tracked. Pictures are crops of the clip's grid."""

    frames: np.ndarray  # (F, h, w, 3) uint8
    plates: Plates
    corner: tuple[int, int]  # row and column of the crop's first pixel
    camera: Camera
    forms: dict[str, Form]
    dt: float
    bits: dict[str, np.ndarray] = field(default_factory=dict)  # id -> (F, H, W/8), the packed masks of whole frames
    foreign: tuple[str, ...] = ()  # ids of masks that move and are not in `forms`
    whole: np.ndarray | None = None  # (F, H, W, 3) uint8, the frames before they were cropped
    free: tuple[np.ndarray, np.ndarray] | None = None  # which pixels show the background, see `uncovered`
    rules: Rules = field(default_factory=Rules)

    def mask(self, i: str, f: int) -> np.ndarray:
        (y, x), (h, w) = self.corner, self.frames.shape[1:3]
        return np.unpackbits(self.bits[i][f, y : y + h], axis=-1, count=x + w)[:, x:].astype(bool)

    def gone(self, i: str) -> int:
        """The first frame in which body `i` is out of the picture: its last mask before that lies at the edge. The number of frames
        when it stays, or when nobody knows where it went."""
        shown = np.flatnonzero(self.bits[i].any((1, 2)))
        if not len(shown):
            return len(self.frames)
        last = np.unpackbits(self.bits[i][shown[-1]], axis=-1, count=self.camera.size[0])
        return int(shown[-1]) + 1 if last.sum() > last[EDGE:-EDGE, EDGE:-EDGE].sum() else len(self.frames)

    def uncovered(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixels that show the background, twice (F, h, w/8), packed: those that nothing that moves comes near to, neither
        in the frame nor in the next ones, so that no blur is left in them; and those just outside of every mask."""
        covered = [np.any([self.mask(i, f) for i in self.bits], 0).astype(np.uint8) for f in range(len(self.frames))]
        around = [np.max(covered[max(f - 1, 0) : f + 2], 0) for f in range(len(covered))]
        return tuple(np.stack([np.packbits(cv2.dilate(one, np.ones((n, n), np.uint8)) == 0, axis=-1) for one in some])
                     for some, n in ((around, 9), (covered, 5)))  # fmt: skip

    def plate(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """The background of frame `f`: the mean of the nearest frames that show it, because shadows move along with what
        falls; where none is near, that of `plates`; and what only ever shows close to a body, from there."""
        image, known = self.plates.at(f)
        if self.free is None:
            return image, known
        order = sorted((g for g in range(len(self.frames)) if 0 < abs(g - f) <= NEAR), key=lambda g: abs(g - f))
        total, seen = np.zeros(image.shape, np.uint16), np.zeros(known.shape, np.uint16)
        for g in order:
            new = np.unpackbits(self.free[0][g], axis=-1, count=known.shape[1]) * (seen < 3)
            total += self.frames[g] * new[..., None]
            seen += new
        y, x = np.nonzero(~known & (seen == 0))
        for g in order:
            new = (self.free[1][g, y, x >> 3] >> (7 - (x & 7)) & 1).astype(np.uint16) * (seen[y, x] < 3)
            total[y, x] += self.frames[g, y, x] * new[:, None]
            seen[y, x] += new
        near = seen > 0
        image[near] = (total[near] + seen[near, None] // 2) // seen[near, None]
        return image, known | near

    def shot(self, f: int, by: int, ids: set[str], over: np.ndarray | None = None) -> Shot:
        """Frame `f`, or the mean of the frames `over`, with pixels `by` times as large, to fit the bodies `ids`."""
        plate, known = self.plate(f)
        blocked = self._blocked(f, plate, ids)
        frame = LINEAR[self.frames[f]] if over is None else np.mean([LINEAR[self.frames[k]] for k in over], 0)
        plate = LINEAR[plate]
        labels = {i: self.mask(i, f).astype(np.float32) for i in self.bits if i in ids}
        if by == 1:
            return Shot(frame, plate, known, self.camera, self.corner, self.rules, blocked, labels)
        h, w = (n // by * by for n in frame.shape[:2])
        size = (w // by, h // by)
        small = lambda x: cv2.resize(x[:h, :w], size, interpolation=cv2.INTER_AREA)
        K = self.camera.K.copy()
        K[:2] /= by
        camera = replace(self.camera, K=K, size=tuple(n // by for n in self.camera.size))
        weight = small(known.astype(np.float32))
        shrunk = small(plate * known[..., None]) / np.maximum(weight, 1e-3)[..., None]
        corner = tuple(n // by for n in self.corner)
        labels = {i: small(m) for i, m in labels.items()}
        blocked = small(blocked.astype(np.float32)) > 0
        return Shot(small(frame), shrunk, weight > 0.5, camera, corner, self.rules.coarser(by), blocked, labels)

    def _blocked(self, f: int, plate: np.ndarray, ids: set[str]) -> np.ndarray:
        """Pixels that show something else that moves."""
        out = np.zeros(plate.shape[:2], np.uint8)
        off = np.abs(self.frames[f].astype(np.int16) - plate).max(-1) > 14
        for i in self.bits:
            if i in self.foreign:  # its mask may hold still things as well, e.g. what carries it
                out |= cv2.morphologyEx(
                    (off & self.mask(i, f)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)
                )
            elif i not in ids:
                out |= self.mask(i, f).astype(np.uint8)
        return cv2.dilate(out, np.ones((9, 9), np.uint8)) > 0


# --- many frames at once ---------------------------------------------------------------------------

_scene: Scene | None = None  # what the workers of a `Crew` inherit


class Crew:
    """Processes that all hold the same scene."""

    def __init__(self, scene: Scene, workers: int) -> None:
        global _scene
        _scene = self.scene = scene
        self.pool = ProcessPoolExecutor(workers, mp_context=get_context("fork")) if workers > 1 else None

    def map(self, function: Callable, jobs: list[tuple]) -> list[Any]:
        """[function(scene, *job) for job in jobs]"""
        if self.pool is None:
            return [function(self.scene, *job) for job in jobs]
        return list(self.pool.map(_work, [(function, job) for job in jobs]))

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown()


def _work(task: tuple) -> Any:
    cv2.setNumThreads(1)
    function, job = task
    return function(_scene, *job)


# Extra softness, margin (both in px of the picture that is fitted; margin -1: fit the masks), rounds.
USUAL = ((2.0, 3, 3), (0.0, 2, 6))
LOST = ((6.0, -1, 8), *USUAL)
CLOSE = ((0.0, 2, 5),)
BETTER = 2.0  # by how much another fit must be better to be taken
AGREE = 0.5  # a body that covers less of its mask, or its mask less of it, is lost
NEAR = 12  # frames to both sides in which the background of a frame is looked for


@dataclass
class Start:
    """Where a fit begins and what is believed. Bodies without a belief are held where they are."""

    poses: dict[str, Pose]
    motion: dict[str, Motion]
    beliefs: dict[str, Belief]
    steps: tuple = USUAL
    resting: bool = False


@dataclass
class Found:
    """What a fit of one frame gave, without its pictures."""

    look: dict[str, Belief]  # pose, motion and what the picture alone knows about them
    info: dict[str, np.ndarray]  # (6, 6) of the pose, from the picture alone
    misfit: dict[str, float]  # per body, see `misfit`
    value: dict[str, float]  # per body: how badly the picture, the masks and the rules of contact are met
    doubt: dict[str, float]  # per body: how badly the belief is met
    score: float  # both, for the whole frame
    smear: dict[str, float]  # px
    seen: dict[str, float]  # share of the body's picture that nothing hides
    agree: dict[str, float]  # what its mask and its drawing have in common, of what both cover together
    offset: dict[str, tuple[np.ndarray, np.ndarray]]  # px and 1/px^2 of every line end


def fit(scene: Scene, f: int, start: Start, shutter: Shutter, by: int, over: np.ndarray | None = None) -> Found:
    shot = scene.shot(f, by, set(start.poses), over)
    done = settle(shot, scene.forms, start.poses, start.motion, shutter, start.steps, start.beliefs, start.resting)
    picture, results = done.picture, done.results
    each, value, agree, score = misfit(picture)
    value = {i: x + sum(rule.cost for rule in done.rules if i in rule.rows) for i, x in value.items()}
    score += sum(rule.cost for rule in done.rules)
    doubt = {i: one.cost(done.poses[i], done.motion[i]) for i, one in start.beliefs.items()}
    seen = {i: sum(s.sum() for s in picture.share[i].values()) / max(b.cover.mean(0).sum(), 1.0)
            for i, b in picture.bodies.items()}  # fmt: skip
    look = {i: Belief(done.poses[i], done.motion[i], results[i].info if i in results else np.zeros((12, 12)))
            for i in done.poses}  # fmt: skip
    return Found(look, {i: r.pose_info(start.beliefs[i]) for i, r in results.items()}, each, value, doubt, score + sum(doubt.values()),
                 {i: r.smear for i, r in results.items()}, seen, agree,
                 {i: (r.offset, r.weight) for i, r in results.items()})  # fmt: skip


def misfit(picture: Picture) -> tuple[dict[str, float], dict[str, float], dict[str, float], float]:
    """Per body: the RMS of the residual around it in units of the pixel scatter, single pixels limited to 5; and what
    that and the body's mask cost, for a body drawn where its mask is not would fit perfectly in the colours it finds
    there. Then what the two have in common, and the cost of the whole frame."""
    r, weight = picture.residual()
    square, count = np.minimum((r * r).mean(-1), 25), picture.shot.rules.count
    out, value, agree, score = {}, {}, {}, count * picture.cost()
    for i, b in picture.bodies.items():
        near = cv2.dilate((b.cover.max(0) > 0.01).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        near &= weight[b.window] > 0
        out[i] = float(np.sqrt(square[b.window][near].mean())) if near.any() else 9.0
        value[i] = 0.5 * count * float(square[b.window][near].sum())
        if i in picture.shot.labels:
            mask, drawn = picture.shot.labels[i], sum(picture.share[i].values())
            both = np.minimum(mask[b.window], drawn).sum()
            size = max(float(mask.sum() + drawn.sum() - both), 1.0)
            agree[i] = float(both / size)
            wrong = 32 * count * size * max(0.0, 1 - agree[i] - 0.15) ** 2
            value[i] += wrong
            score += wrong
    for i, mask in picture.shot.labels.items():
        if i not in out:  # it left the crop
            out[i], value[i], agree[i] = 9.0, 32 * count * float(mask.sum()), 0.0
            score += value[i]
    return out, value, agree, score


def compete(crew: Crew, starts: dict[int, list[Start]], shutter: Shutter, by: int, track: Track | None = None,
            over: np.ndarray | None = None) -> dict[int, Found]:  # fmt: skip
    """Fit every frame from all its starts and keep the best; when single bodies did better in another try, put the best of
    each together and look again. With a `track`, the frames decide together, see `paths`; `over`: see `Scene.shot`."""
    jobs = [(f, start, shutter, by, over) for f, some in starts.items() for start in some]
    found: dict[int, list[Found]] = {f: [] for f in starts}
    for (f, *_), one in zip(jobs, crew.map(fit, jobs)):
        found[f].append(one)
    if track is None:
        best = {f: min(some, key=lambda x: x.score) for f, some in found.items()}
        take = {f: _each(some, best[f]) for f, some in found.items()}
    else:
        best = {f: min(some, key=_seen) for f, some in found.items()}
        take = paths(found, track, crew.scene.dt)
    mixed = {}
    for f, one in best.items():
        chosen = {i: take[f].get(i, one) for i in one.look}
        if len({id(x) for x in chosen.values()}) == 1:
            best[f] = next(iter(chosen.values()))
        else:
            look = {i: x.look[i] for i, x in chosen.items()}
            mixed[f] = replace(starts[f][0], poses={i: x.pose for i, x in look.items()},
                               motion={i: x.motion for i, x in look.items()}, steps=CLOSE)  # fmt: skip
    for f, one in zip(mixed, crew.map(fit, [(f, start, shutter, by, over) for f, start in mixed.items()])):
        if (one.score < best[f].score) if track is None else (_seen(one) < _seen(best[f]) + BETTER * len(one.doubt)):
            best[f] = one
    return best


def _seen(one: Found) -> float:
    """What speaks against a fit, without what the frames around it say."""
    return one.score - sum(one.doubt.values())


def _each(some: list[Found], best: Found) -> dict[str, Found]:
    """For every body the fit that is best for it alone, if that is clearly better than `best`."""
    cost = lambda one, i: one.value.get(i, np.inf) + one.doubt.get(i, 0.0)
    take = {i: min(some, key=lambda one: cost(one, i)) for i in best.look}
    return {i: one if cost(one, i) < cost(best, i) - BETTER else best for i, one in take.items()}


def paths(found: dict[int, list[Found]], track: Track, dt: float) -> dict[int, dict[str, Found]]:
    """Per frame and body the fit to take: those that together cost least, where every fit costs what the picture says
    against it, and every step to the next frame what `link` says. A run of frames that were misread the same way confirms
    itself in `expect`; here it has to pay for getting in and out, and for every frame that another fit explains better."""
    out: dict[int, dict[str, Found]] = {f: {} for f in found}
    for i, known in track.seen.items():
        here = {f: [one for one in some if i in one.info] for f, some in found.items()}
        here = {f: some for f, some in sorted(here.items()) if some}
        cost: dict[int, np.ndarray] = {}
        back: dict[int, np.ndarray] = {}
        for f, some in here.items():
            before = [one.look[i] for one in here[f - 1]] if f - 1 in here else [known[f - 1]] if f - 1 in known else []
            cost[f] = np.array([one.value[i] for one in some])
            if before:
                steps = np.array([[link(a, one.look[i], dt) for a in before] for one in some]) + cost.get(f - 1, 0.0)
                back[f], cost[f] = steps.argmin(1), cost[f] + steps.min(1)
            if f + 1 not in here and f + 1 in known:
                cost[f] = cost[f] + [link(one.look[i], known[f + 1], dt) for one in some]
        k = 0
        for f in reversed(here):
            k = int(back[f + 1][k]) if f + 1 in here else int(np.argmin(cost[f]))
            out[f][i] = here[f][k]
    return out


@dataclass
class Rest:
    """The poses before and after the motion, and when each body leaves the one and reaches the other."""

    stand: dict[str, Pose]
    lie: dict[str, Pose]
    first: dict[str, int]  # the first frame in which the body may have moved
    last: dict[str, int]  # the last one

    def known(self, f: int) -> dict[str, Pose]:
        before = {i: pose for i, pose in self.stand.items() if f < self.first[i]}
        return before | {i: pose for i, pose in self.lie.items() if f > self.last[i]}


def moves(scene: Scene, i: str, over: np.ndarray, order: range, limit: float = 0.25) -> int:
    """The first frame in `order` in which body i is not where the mean of the frames `over` shows it, less two frames.

    The shift comes from one linear step on the rim of its mask, with a gain and an offset of its own, so that a shadow
    does not count as motion."""

    def light(f: int) -> np.ndarray:
        return cv2.GaussianBlur(LINEAR[scene.frames[f]].sum(-1), (0, 0), 1.0)

    def others(f: int) -> np.ndarray:
        seen = (
            np.any([scene.mask(j, f) for j in scene.bits if j != i], 0) if len(scene.bits) > 1 else np.zeros_like(mask)
        )
        return cv2.dilate(seen.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0

    middle = int(over[len(over) // 2])
    mask = scene.mask(i, middle)
    wide = np.ones((7, 7), np.uint8)
    rim = (cv2.dilate(mask.astype(np.uint8), wide) > cv2.erode(mask.astype(np.uint8), wide)) & ~others(middle)
    base = np.mean([light(f) for f in over], 0)
    slope = np.stack([cv2.Sobel(base, cv2.CV_32F, *way, scale=1 / 8) for way in ((1, 0), (0, 1))], -1)
    above = 0
    for f in order:
        on = rim & ~others(f)
        shift = np.inf
        if on.sum() > 50:
            columns = np.c_[-slope[on], base[on], np.ones(on.sum())]
            shift = np.linalg.norm(np.linalg.lstsq(columns, light(f)[on], rcond=None)[0][:2])
        above = above + 1 if shift > limit else 0
        if above == 3:  # one frame alone may be a hiccup of the file
            return f - 4 * order.step
    return order.stop


def _start(scene: Scene, track: Track, f: int, rest: Rest) -> Start | None:
    """Where the frames around frame `f` expect the bodies. None when all of them are at rest."""
    known = rest.known(f)
    beliefs = {i: expect(some, f, scene.dt) for i, some in track.seen.items() if i not in known}
    beliefs = {i: one for i, one in beliefs.items() if one is not None and inside(scene, i, one.pose)}
    if not beliefs:
        return None
    return Start(known | {i: one.pose for i, one in beliefs.items()},
                 {i: Motion() for i in known} | {i: one.motion for i, one in beliefs.items()}, beliefs)  # fmt: skip


def flat(form: Form, pose: Pose, onto: float = 1.0) -> list[Pose]:
    """The body turned as little as possible until one of its axes is upright, for each of the two that are nearest to it:
    the ways to lie flat. With `onto` 0 until one of its short sides is level, for both: the ways to tip about an edge that
    stays down. Then lowered or lifted until it touches the table."""
    out, up = [], np.array([0, 0, 1.0])
    axes = form.normals @ geom.quat_to_mat(pose[1]).T
    pick = np.argsort(-axes[:, 2])[:2] if onto else 2 * np.argsort(form.size)[:2] + 1
    for axis in axes[pick]:
        side = np.cross(axis, up)
        angle = np.arccos(np.clip(axis[2], -1, 1)) - np.arccos(onto)
        pos, quat = moved(pose, np.r_[0, 0, 0, angle * side / max(np.linalg.norm(side), 1e-9)])
        low = (form.corners @ geom.quat_to_mat(quat).T)[:, 2].min() + pos[2] - form.radius
        out.append((pos - low * up, quat))
    return out


def _put(scene: Scene, track: Track, f: int, found: Found, start: Start) -> None:
    keep = {i: one for i, one in found.look.items() if inside(scene, i, one.pose) and found.agree.get(i, 1) > AGREE}
    track.put(f, {i: one if i in start.beliefs else certain(one.pose) for i, one in keep.items()})


def follow(
    crew: Crew, track: Track, frames: range, rest: Rest, shutter: Shutter, by: int
) -> dict[int, dict[str, float]]:
    """Track frame by frame in the order of `frames`, writing into `track`; the frames before the first must be there.

    Every frame starts where the motion so far would take it, where the bodies were in the last frame, because a blow may
    have stopped them, and farther on, because one may have pushed them. Returns the misfit per frame and body."""
    out = {}
    for f in frames:
        start = _start(crew.scene, track, f, rest)
        if start is None:
            continue
        last = {
            i: some[f - frames.step].pose
            for i, some in track.seen.items()
            if i in start.beliefs and f - frames.step in some
        }
        farther = {i: between(pose, start.poses[i], 1.6) for i, pose in last.items()}
        starts = [
            start,
            replace(start, steps=LOST),
            *(replace(start, poses=start.poses | some) for some in (last, farther)),
        ]
        best = compete(crew, {f: starts}, shutter, by)[f]
        _put(crew.scene, track, f, best, start)
        out[f] = best.misfit
    return out


def inside(scene: Scene, i: str, pose: Pose, least: float = 0.3) -> bool:
    """Does the picture still show a useful part of the body?"""
    form = scene.forms[i]
    R = geom.quat_to_mat(pose[1])
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 7)] * 3), -1).reshape(-1, 3) * form.size / 2
    pixel, depth = scene.camera.project(grid @ R.T + pose[0])
    ok = (depth > 0) & (pixel > 0).all(1) & (pixel < np.array(scene.camera.size)).all(1)
    return bool(ok.mean() > least)


def join(scene: Scene, one: Track, two: Track, cost: dict[int, dict[int, dict[str, float]]], frames: range) -> Track:
    """The forward track up to some frame and the backward one after it, per body, where that costs least.

    `cost[1][f][id]`, `cost[-1][f][id]` are the misfits of both. A jump at the seam costs one misfit per 10 px."""
    out = one.copy()
    for i in one.seen:
        both = [f for f in frames if f in one.seen[i] and f in two.seen[i]]
        if not both:
            continue
        a, b = (np.array([cost[way].get(f, {}).get(i, 1.0) ** 2 for f in both]) for way in (1, -1))
        corners = []
        for pos, quat in (one.rows(i), two.rows(i)):
            corners.append(scene.forms[i].corners @ geom.quat_to_mat(quat[both]).transpose(0, 2, 1) + pos[both, None])
        gap = np.linalg.norm(scene.camera.project(corners[0])[0] - scene.camera.project(corners[1])[0], axis=-1).mean(1)
        # Forward up to and with both[k - 1], backward from both[k] on.
        total = np.r_[0, np.cumsum(a)] + np.r_[np.cumsum(b[::-1])[::-1], 0]
        total += np.r_[0, (gap / 10) ** 2]
        k = int(np.argmin(total))
        if k < len(both):
            before = {f: x for f, x in one.seen[i].items() if f < both[k]}
            out.seen[i] = before | {f: x for f, x in two.seen[i].items() if f >= both[k]}
    return out


def sweep(crew: Crew, track: Track, frames: list[int], rest: Rest, shutter: Shutter, by: int, tries: bool,
          steps=USUAL) -> dict[int, Found]:  # fmt: skip
    """Fit all `frames` once more with what their neighbours say now, and write them into `track`. With `tries`, also from
    exactly where the neighbours expect each body, from the masks, and with one side of every body level on the table: a
    box that leans towards the camera looks almost like one that leans away from it."""
    starts = {}
    for f in frames:
        start = _start(crew.scene, track, f, rest)
        if start is None:
            continue
        here = {i: one for i, one in track.at(f).items() if i in start.beliefs}
        now = replace(start, steps=steps, poses=start.poses | {i: one.pose for i, one in here.items()},
                      motion=start.motion | {i: replace(start.motion[i], velocity=one.motion.velocity, spin=one.motion.spin)
                                             for i, one in here.items()})  # fmt: skip
        starts[f] = [now]
        if tries:
            level = {
                i: flat(crew.scene.forms[i], pose, onto=0.0) for i, pose in now.poses.items() if i in start.beliefs
            }
            others = [start, replace(start, steps=LOST)]
            starts[f] += others + [
                replace(now, poses=now.poses | {i: two[k] for i, two in level.items()}) for k in (0, 1)
            ]
    found = compete(crew, starts, shutter, by, track if tries else None)
    for f, one in found.items():
        _put(crew.scene, track, f, one, starts[f][0])
    return found
