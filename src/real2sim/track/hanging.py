"""A rigid thing of any shape in the frames of a clip: found by its outline and by paint that is known to be on it.

It hangs, sinks or is carried, so it moves by a few pixels from frame to frame, and every frame is measured alone: the frames
around it only say where to start and how fast the thing is, because a rolling shutter sees every picture row at its own time.
The outline of a round thing says nothing about its turn; a print does, and so does whatever sticks out of it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import cv2
import numpy as np

from ..contract import Camera, Clip, Masks, Refused, geom
from ..register.fit import LINE_SIGMA, Found, Lines, Picture, moved, pose_rows, slopes, solve, weights
from .rim import Form, rim, through

Pose = tuple[np.ndarray, np.ndarray]  # position (3,), quaternion (4,)

LINEAR = geom.srgb_to_linear(np.arange(256) / 255).astype(np.float32)
APART, RIVAL = 10.0, 1.15  # degrees; how much worse another turn has to fit before the better one is believed
STILL = 1e-5  # m, rad: a fit that moves less is done
AWAY = 4.0  # px: masks are right within this
CLEAR = 8.0  # px along the outline: what is this close to something hidden may be the edge of what hides it
DOWN = -0.3  # z of the outward normal below which a side is an underside, which sinks into a soft thing first
SOFTEN = 0.7  # px, blur of the picture before lines are searched
PRINT_BLUR, PRINT_WIDE = 0.8, 6.0  # px: paint is what lies between these two blurs, broad shading is not
ALIKE = 0.7  # what is left over of a print, in units of its contrast, when it is the same one
PRINT_SIGMA = 0.07  # px: the paint is never taken to be placed better than this
SIZE = 0.0035  # relative error of the thing's size: moves it along the ray, whatever the frame
FORM = np.r_[np.full(3, 2e-4), np.full(3, np.radians(0.3))]  # m, rad: what a wrong form of the mesh may do to a pose
MASK_SIGMA = 1.5  # px: how far a whole piece of a mask's outline may be off
FLAT = np.eye(6)[:, [0, 1, 5]]  # what a thing that lies there may do: x, y and the turn about the vertical


@dataclass(frozen=True)
class Paint:
    """A pattern on the surface, as one picture showed it."""

    points: np.ndarray  # (N, 3) m, asset frame
    tone: np.ndarray  # (N,) without the broad shading
    mix: np.ndarray  # (3,) the mix of the colour channels that shows it best
    turn: float = 0.0  # rad, how well it is known where it sits around the upright axis: the same error in all frames


@dataclass
class Film:
    """The frames of a clip in linear light, and which thing every pixel shows."""

    clip: Clip
    masks: Masks
    camera: Camera
    readout_s: float
    last: int  # no frame after this one is ever read
    _whole: np.ndarray | None = field(default=None, repr=False)
    _kept: dict = field(default_factory=dict, repr=False)  # the pictures of the frame that was asked for last

    def __post_init__(self) -> None:
        if self.clip.static_camera is False or np.asarray(self.camera.T_world_cam).ndim != 2:
            raise Refused("moving_camera", "one still camera is needed")
        if not tuple(self.masks.size) == tuple(self.clip.size) == tuple(self.camera.size):
            raise Refused("sizes_differ", f"clip {self.clip.size}, masks {self.masks.size}, camera {self.camera.size}")
        self._whole = self.clip.read(0, self.last + 1)
        self.row = {int(f): k for k, f in enumerate(self.masks.frames) if f <= self.last}
        if len(self.row) != self.last + 1:
            raise Refused("masks_missing", f"{len(self.row)} of the first {self.last + 1} frames have masks")

    @property
    def dt(self) -> float:
        return float(np.median(np.diff(self.clip.t)))

    def crop(self, f: int, x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, tuple[int, int]]:
        """Part of frame f as shown, uint8, and its first column and row; cut off at the picture's border."""
        if f > self.last:
            raise ValueError(f"frame {f} must not be read, the last one is {self.last}")
        w, h = self.clip.size
        x0, y0, x1, y1 = (int(np.clip(v, 0, m)) for v, m in ((x0, w), (y0, h), (x1, w), (y1, h)))
        return self._whole[f, y0:y1, x0:x1], (x0, y0)

    def picture(self, f: int, box: np.ndarray) -> Picture:
        """The part of frame f around `box` (x0, y0, x1, y1), ready to be searched."""
        return self._keep(f, "light", box, self._light)

    def outline(self, i: str, f: int) -> Picture:
        """The mask of i in frame f as a picture."""
        make = lambda f, box: Picture(
            np.repeat(self.mask(i, f)[..., None].astype(np.float32), 3, 2), self.clip.size, blur=SOFTEN
        )
        return self._keep(f, i, np.r_[0, 0, self.clip.size], make)

    def bands(self, i: str, f: int, box: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """(h, w, 3) linear light of thing i between a small and a large blur around `box`, and its first column and row."""
        return self._keep(f, f"bands of {i}", box, lambda f, box: self._bands(i, f, box))

    def _keep(self, f: int, kind: str, box: np.ndarray, make: Callable) -> Any:
        if self._kept.get("frame") != f:
            self._kept = {"frame": f}
        here = np.r_[np.maximum(box[:2], 0), np.minimum(box[2:], self.clip.size)]
        if (
            kind not in self._kept
            or (here[:2] < self._kept[kind][0][:2]).any()
            or (here[2:] > self._kept[kind][0][2:]).any()
        ):
            wide = np.r_[np.maximum(here[:2] - 16, 0), np.minimum(here[2:] + 16, self.clip.size)].astype(int)
            self._kept[kind] = wide, make(f, wide)
        return self._kept[kind][1]

    def _light(self, f: int, box: np.ndarray) -> Picture:
        part, corner = self.crop(f, *box)
        return Picture(part, self.clip.size, corner, 1.0, SOFTEN)

    def _bands(self, i: str, f: int, box: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        """Both blurs take the mean over the thing alone, or a bright wall behind it would shine into its paint."""
        pad = int(3 * PRINT_WIDE)
        part, (x, y) = self.crop(f, *(box + [-pad, -pad, pad, pad]))
        own = self.mask(i, f)[y : y + part.shape[0], x : x + part.shape[1]].astype(np.float32)
        own = cv2.erode(own, np.ones((5, 5), np.uint8), borderValue=1)[..., None]
        light = LINEAR[part] * own
        fine, wide = (
            cv2.GaussianBlur(light, (0, 0), blur) / np.maximum(cv2.GaussianBlur(own, (0, 0), blur), 0.05)[..., None]
            for blur in (PRINT_BLUR, PRINT_WIDE)
        )
        out = (fine - wide) * own
        return out[box[1] - y : box[3] - y, box[0] - x : box[2] - x], (int(box[0]), int(box[1]))

    def same(self, f: int, g: int) -> bool:
        """Is frame f a copy of frame g?"""
        return bool(np.array_equal(self._whole[f, ::4, ::4], self._whole[g, ::4, ::4]))

    def shows(self, i: str, f: int, pixel: np.ndarray) -> np.ndarray:
        """(N,) bool: the mask of i covers these places; False outside the picture."""
        x, y = np.floor(np.nan_to_num(pixel, nan=-1.0)).astype(int).T
        ok = (x >= 0) & (y >= 0) & (x < self.clip.size[0]) & (y < self.clip.size[1])
        byte = self.masks.bits[i][self.row[f], np.where(ok, y, 0), np.where(ok, x, 0) >> 3]
        return ok & ((byte >> (7 - (np.where(ok, x, 0) & 7)) & 1) > 0)

    def mask(self, i: str, f: int) -> np.ndarray:
        """(H, W) bool."""
        return np.unpackbits(self.masks.bits[i][self.row[f]], axis=-1, count=self.clip.size[0]).astype(bool)

    def late(self, pixel: np.ndarray) -> np.ndarray:
        """(N,) s: how much later than the frame's time these places were read."""
        return (pixel[:, 1] / self.clip.size[1] - 0.5) * self.readout_s


@dataclass
class Seen:
    """What one frame says about a thing."""

    pose: Pose
    info: np.ndarray  # (6, 6) as in `Poses`, from the picture alone
    coverage: float  # share of the outline that may be seen and was found
    rms_px: float  # of the outline
    count: int  # samples of the outline that were used
    print_rms: float  # what the paint leaves over, in units of its contrast; NaN without paint
    lines: Lines = field(repr=False)
    found: Found = field(repr=False)


def fit(film: Film, i: str, form: Form, f: int, pose: Pose, speed: np.ndarray, *, paint: Paint | None = None,
        reach: Iterable[float] = (4.0, 2.5, 2.5), steps: int = 2, free: np.ndarray | None = None,
        by_mask: bool = False) -> Seen:  # fmt: skip
    """The pose of thing i in frame f, from one that is right within some px. `free` (6, M): the directions in which it may
    change; None: all. `by_mask`: the outline is that of the mask, for things whose edge the picture does not show well."""
    free = np.eye(6) if free is None else free
    reach = tuple(reach)
    for distance in reach:
        for _ in range(steps):
            seen = _look(film, i, form, f, pose, speed, distance, paint, by_mask)
            if seen.system is None:
                break
            rows, residual, weight = seen.system
            delta, _ = solve(rows @ free, residual, weight)
            pose = moved(*pose, free @ delta)
            if np.abs(free @ delta).max() < STILL:
                break
    seen = _look(film, i, form, f, pose, speed, reach[-1], paint, by_mask)
    ok = seen.found.ok
    info = np.zeros((6, 6))
    if seen.system is not None:
        rows, _, weight = seen.system
        info = rows.T @ (rows * weight[:, None]) * ((LINE_SIGMA / MASK_SIGMA) ** 2 if by_mask else 1)
    rms = float(np.sqrt(np.mean(np.clip(seen.found.offset[ok], -1, 1) ** 2))) if ok.any() else np.inf
    return Seen(
        pose, info, float(ok.mean()) if len(ok) else 0.0, rms, int(ok.sum()), seen.print_rms, seen.lines, seen.found
    )


@dataclass
class _Look:
    lines: Lines
    found: Found
    print_rms: float
    system: tuple[np.ndarray, np.ndarray, np.ndarray] | None  # rows, residual and weight of outline and paint


def _look(film: Film, i: str, form: Form, f: int, pose: Pose, speed: np.ndarray, reach: float, paint: Paint | None,
          by_mask: bool) -> _Look:  # fmt: skip
    lines = rim(form, film.camera, *pose).lines
    lines = _in_time(film, lines, pose, speed)
    lines = lines[~_covered(film, i, f, lines, by_mask)]
    if not len(lines):
        return _Look(lines, Found(np.zeros(0), np.zeros(0), np.zeros((0, 3)), np.zeros(0)), np.nan, None)
    margin = reach + 8
    box = np.r_[np.floor(lines.pixel.min(0) - margin), np.ceil(lines.pixel.max(0) + margin)].astype(int)
    picture = film.outline(i, f) if by_mask else film.picture(f, box)
    found = halfway(picture, lines, reach)
    rows, residual = [pose_rows(film.camera, lines, *pose)], [-found.offset]
    weight = [weights(lines, found) * _fair(found.offset)]
    left = np.nan
    if paint is not None and (known := _paint(film, i, f, pose, speed, paint)):
        for table, part in zip((rows, residual, weight), known[:3]):
            table.append(part)
        left = known[3]
    if found.ok.sum() < 12:
        return _Look(lines, found, left, None)
    return _Look(lines, found, left, tuple(np.concatenate(table) for table in (rows, residual, weight)))


def halfway(picture: Picture, lines: Lines, reach: float, least: float = 0.02) -> Found:
    """Where the light is halfway between what lies inside and outside of an outline, within `reach` px of every sample.

    An outline has an even surface on both sides, so all of the step tells its place: the scatter is a fifth of that of the
    steepest place, which `register.fit.search` looks for because it has to do with creases as well, and motion blur leaves
    the middle where it is. `least`: a step below this, in units of linear light, is no outline."""
    n = len(lines)
    level = 1.5  # px at both ends of the way that tell the two levels
    o = np.arange(-reach - level, reach + level + 1e-6, 0.25)
    profile = picture.at(lines.pixel[:, None] + o[None, :, None] * lines.normal[:, None]).astype(np.float64)
    ends = np.abs(o) >= reach - 1e-6
    inner, outer = profile[:, ends & (o < 0)].mean(1), profile[:, ends & (o > 0)].mean(1)
    step = outer - inner
    piece = lines.edge - lines.edge.min(initial=0)  # which change of colour it is, is the same for a whole piece
    whole = np.isfinite(step).all(1)
    usual = np.stack([np.bincount(piece, np.where(whole, step[:, c], 0.0)) for c in range(3)], -1)
    usual = (usual / np.maximum(np.linalg.norm(usual, axis=1, keepdims=True), 1e-9))[piece]
    size = (step * usual).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        way = np.einsum("nkc,nc->nk", profile - inner[:, None], usual) / size[:, None] - 0.5
    beyond = way > 0
    k = np.clip(np.argmax(beyond, 1), 1, len(o) - 1)
    row = np.arange(n)
    low, high = way[row, k - 1], way[row, k]
    offset = o[k - 1] + 0.25 * -low / np.where(high > low, high - low, 1)
    once = np.abs(np.diff(beyond.astype(int), axis=1)).sum(1) == 1
    even = size > 0.7 * np.linalg.norm(step, axis=1)
    ok = np.isfinite(profile).all((1, 2)) & once & beyond[:, -1] & even & (size > least) & (np.abs(offset) <= reach)
    return Found(np.where(ok, offset, np.nan), ok.astype(float), step, np.zeros(n))


def _fair(offset: np.ndarray, least: float = 0.1) -> np.ndarray:
    """(N,) how much each sample counts: little when it is far off by the scatter of all, as where the thing's form is not
    quite that of its mesh."""
    size = np.abs(offset)
    scatter = max(1.4826 * float(np.nanmedian(size)), least) if np.isfinite(size).any() else least
    return 1 / (1 + (np.nan_to_num(size) / (2.5 * scatter)) ** 2) ** 2


def _flow(film: Film, local: np.ndarray, pose: Pose, speed: np.ndarray) -> np.ndarray:
    """(N, 2) px/s: how places (N, 3) of the thing move through the picture."""
    arm = local @ geom.quat_to_mat(pose[1]).T
    velocity = speed[:3] + np.cross(speed[3:], arm)
    across = [np.broadcast_to(np.eye(2)[k], (len(local), 2)) for k in (0, 1)]
    return np.stack([(slopes(film.camera, arm + pose[0], n) * velocity).sum(1) for n in across], -1)


def _in_time(film: Film, lines: Lines, pose: Pose, speed: np.ndarray) -> Lines:
    """The samples where they are seen: each at the time at which its row was read."""
    if not len(lines) or not film.readout_s or not np.any(speed):
        return lines
    flow = _flow(film, lines.local, pose, speed)
    pixel = lines.pixel
    for _ in range(2):
        pixel = lines.pixel + flow * film.late(pixel)[:, None]
    return replace(lines, pixel=pixel)


def _covered(film: Film, i: str, f: int, lines: Lines, by_mask: bool) -> np.ndarray:
    """(N,) bool: something else is in front of the outline here or may be, or the picture ends."""
    outer, inner = lines.pixel + AWAY * lines.normal, lines.pixel - AWAY * lines.normal
    edge = np.array(film.clip.size) - 3
    bad = ((lines.pixel < 3) | (lines.pixel > edge)).any(1)
    for o in film.masks.objects:
        if o.id == i:
            continue
        bad |= film.shows(o.id, f, inner)
        beside = film.shows(o.id, f, outer)
        # What hangs in front of it, a soft thing that closes around its underside, and for a soft thing any neighbour.
        bad |= beside & (by_mask | (o.role in ("background", "drawn")) | (lines.outward[:, 2] < DOWN))
    if not bad.any() or bad.all():
        return bad
    step = np.linalg.norm(np.diff(lines.pixel, axis=0), axis=1)
    step[step > 3 * CLEAR] = 3 * CLEAR  # the next closed way of the outline, or a gap in it
    way = np.r_[0, np.cumsum(step)]
    at = way[bad]
    k = np.clip(np.searchsorted(at, way), 0, len(at) - 1)
    return np.minimum(np.abs(way - at[k]), np.abs(way - at[np.maximum(k - 1, 0)])) < CLEAR


# --- paint -----------------------------------------------------------------------------------------


def learn(
    film: Film, i: str, form: Form, f: int, pose: Pose, speed: np.ndarray, box: tuple[int, int, int, int]
) -> Paint:
    """The paint of thing i inside `box` (x0, y0, x1, y1) of frame f, where its pose is known."""
    x0, y0, x1, y1 = box
    y, x = np.mgrid[y0:y1, x0:x1] + 0.5
    pixel = np.stack([x, y], -1).reshape(-1, 2)
    points = through(form, film.camera, *pose, pixel)
    for _ in range(2 if np.any(speed) else 0):  # what a row shows is where it was when the row was read
        points = through(form, film.camera, *pose, pixel - _flow(film, points, pose, speed) * film.late(pixel)[:, None])
    ok = np.isfinite(points).all(1) & film.shows(i, f, pixel)
    if ok.sum() < 50 or film.crop(f, *box)[0].shape[:2] != (y1 - y0, x1 - x0):
        raise Refused("print_not_seen", f"the box {box} of frame {f} does not lie on {i}")
    bands, corner = film.bands(i, f, np.array(box))
    layers = bands[y0 - corner[1] : y1 - corner[1], x0 - corner[0] : x1 - corner[0]]
    spread = np.cov(layers.reshape(-1, 3)[ok].T)
    mix = np.linalg.eigh(spread)[1][:, -1]
    mix *= np.sign(mix.sum())
    return Paint(points[ok], (layers.reshape(-1, 3) @ mix)[ok], mix)


def _paint(film: Film, i: str, f: int, pose: Pose, speed: np.ndarray, paint: Paint):
    """Rows, residual and weight of the paint in frame f, and what is left over in units of its contrast; None when too
    little of it is seen or it does not look like it."""
    n = len(paint.points)
    arm = paint.points @ geom.quat_to_mat(pose[1]).T
    world = arm + pose[0]
    velocity = speed[:3] + np.cross(speed[3:], arm)
    pixel = film.camera.project(world)[0]
    pixel = film.camera.project(world + velocity * film.late(pixel)[:, None])[0]
    if not np.isfinite(pixel).all():
        return None
    ok = np.ones(n, bool)
    for dx, dy in ((0, 0), (AWAY, 0), (-AWAY, 0), (0, AWAY), (0, -AWAY)):
        ok &= film.shows(i, f, pixel + [dx, dy])
    if ok.sum() < 0.3 * n:
        return None
    bands, corner = film.bands(i, f, np.r_[np.floor(pixel[ok].min(0)) - 4, np.ceil(pixel[ok].max(0)) + 4].astype(int))
    tone = (bands @ paint.mix).astype(np.float32)
    dy, dx = np.gradient(tone)
    q = (pixel[ok] - corner - 0.5).astype(np.float32)[:, None]
    now, gx, gy = (
        cv2.remap(t, q, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] for t in (tone, dx, dy)
    )
    base = np.c_[paint.tone[ok], np.ones(ok.sum())]
    weight = np.ones(ok.sum())
    for _ in range(3):  # the camera's gain, the light on it, and what does not fit
        gain = np.linalg.lstsq(base * weight[:, None], now * weight, rcond=None)[0]
        left = now - base @ gain
        scatter = max(1.4826 * float(np.median(np.abs(left))), 1e-6)
        weight = 1 / (1 + (left / (3 * scatter)) ** 2)
    contrast = float(np.std(base @ gain))
    if gain[0] <= 0 or contrast < 0.7 * np.std(left):
        return None
    across = [slopes(film.camera, world[ok], np.broadcast_to(np.eye(2)[k], (ok.sum(), 2))) for k in (0, 1)]
    slope = gx[:, None] * across[0] + gy[:, None] * across[1]
    rows = np.concatenate([slope, np.cross(arm[ok], slope)], 1)
    certain = weight**2 / (9 * np.std(left) ** 2)  # neighbours in a blurred picture are not independent
    know = max(float((certain * gx**2).sum()), float((certain * gy**2).sum()), 1e-9)  # 1/px^2
    certain *= min(1.0, 1 / PRINT_SIGMA**2 / know)
    return rows, left, certain, float(np.std(left)) / contrast


def known(film: Film, seen: Seen, turn: float = 0.0) -> np.ndarray:
    """(6, 6) for `Poses.info`: what the picture says, less what the mesh may be wrong by. It makes the thing seem nearer or
    farther, the same in all frames. `turn`: rad, by how much the print may sit elsewhere on the thing."""
    ray, axis = seen.pose[0] - film.camera.T(0)[:3, 3], geom.quat_to_mat(seen.pose[1])[:, 2]
    off = np.diag(FORM**2)
    off[3:, 3:] += turn**2 * np.outer(axis, axis)
    off[:3, :3] += SIZE**2 * np.outer(ray, ray)
    out = np.linalg.inv(np.linalg.pinv(seen.info, rcond=1e-12, hermitian=True) + off)
    return 0.5 * (out + out.T)


# --- through the frames ----------------------------------------------------------------------------


def approach(
    film: Film, i: str, form: Form, start: tuple[int, Pose], frames: range, paint: Paint | None = None
) -> dict[int, Pose]:
    """About where the thing is in every one of `frames`: forwards and backwards from the frame `start`, each frame from
    where the last two put it."""
    first, pose = start
    poses: dict[int, Pose] = {first: pose}
    for way in (range(first, frames.stop), range(first - 1, frames.start - 1, -1)):
        for f in way:
            one, two = poses.get(f - way.step), poses.get(f - 2 * way.step)
            if f != first and film.same(f, f - way.step):
                poses[f] = one
                continue
            guess, speed = one or pose, np.zeros(6)
            if one is not None and two is not None:
                step = np.r_[one[0] - two[0], geom.quat_to_rotvec(geom.quat_mul(one[1], geom.quat_conj(two[1])))]
                guess, speed = moved(*one, step), step / (way.step * film.dt)
            poses[f] = fit(film, i, form, f, guess, speed, paint=paint, reach=(6.0, 2.5)).pose
    return poses


def refine(film: Film, i: str, form: Form, poses: dict[int, Pose], paint: Paint | None = None) -> dict[int, Seen]:
    """Every frame once more, alone, with the speed that the poses of its neighbours give."""
    out: dict[int, Seen] = {}
    for f in sorted(poses):
        if f - 1 in out and film.same(f, f - 1):
            out[f] = out[f - 1]
        else:
            out[f] = fit(film, i, form, f, poses[f], between(film, poses, f), paint=paint, reach=(2.5, 2.5))
    return out


def between(film: Film, poses: dict[int, Pose], f: int) -> np.ndarray:
    """(6,) m/s and rad/s in frame f, from the poses up to two frames away; nothing moved between two copies of a picture."""
    near = [k for k in range(f - 2, f + 3) if k in poses]
    for a, b in pairwise(near):
        if film.same(a, b):
            near = [k for k in near if k >= b] if f >= b else [k for k in near if k <= a]
    if len(near) < 2:
        return np.zeros(6)
    one, two = poses[near[0]], poses[near[-1]]
    turn = geom.quat_to_rotvec(geom.quat_mul(two[1], geom.quat_conj(one[1])))
    return np.r_[two[0] - one[0], turn] / ((near[-1] - near[0]) * film.dt)


# --- where it is at first --------------------------------------------------------------------------


def first_pose(film: Film, i: str, form: Form, f: int, paint: Paint | None, turns: Iterable[float]) -> Seen:
    """The pose in frame f from its mask alone: the asset stands upright, more or less, and is turned by one of `turns`
    (degrees about the vertical)."""
    mask = film.mask(i, f)
    if mask.sum() < 400:
        raise Refused("object_not_seen", f"{i} has no mask to speak of in frame {f}")
    best: list[tuple[float, Seen]] = []
    for turn in turns:
        pose = _laid_on(film, form, mask, geom.rotvec_to_quat(np.radians([0, 0, turn])))
        if pose is None:
            continue
        pose = fit(film, i, form, f, pose, np.zeros(6), reach=(12.0, 8.0, 5.0), by_mask=True).pose
        seen = fit(film, i, form, f, pose, np.zeros(6), reach=(5.0, 3.0))
        best.append((_misfit(seen), seen))
    least, first = min(best, key=lambda one: one[0], default=(1.0, None))
    if least > 0.5:
        raise Refused("pose_not_found", f"no pose of {i} meets its outline in frame {f}")
    if paint:
        return turned_to(film, i, form, f, first, paint)
    for misfit, other in best:
        away = float(np.degrees(geom.quat_angle(other.pose[1], first.pose[1])))
        if away > APART and misfit < RIVAL * least:
            raise Refused(
                "turn_unknown", f"{i} in frame {f} might as well be turned by {away:.0f} degrees; say where a print is"
            )
    return first


def _misfit(seen: Seen) -> float:
    """Mean square of the outline's error in px^2, no sample worth more than 1, and what was not found is worth 1."""
    return (
        float(np.mean(np.where(seen.found.ok, np.minimum(np.nan_to_num(seen.found.offset) ** 2, 1), 1)))
        if len(seen.lines)
        else 1.0
    )


def _laid_on(film: Film, form: Form, mask: np.ndarray, quat: np.ndarray) -> Pose | None:
    """The place at which a form turned like this covers as many pixels as the mask, around the same middle."""
    camera, (h, w) = film.camera, mask.shape
    y, x = np.nonzero(mask)
    want, middle = len(x), np.array([x.mean(), y.mean()]) + 0.5
    T, focal = camera.T(0), camera.K[0, 0]
    size = np.ptp(form.vertices, 0)
    depth = focal * np.sqrt(size[0] * size[2] / want)
    ray = lambda p: np.array([(p[0] - camera.K[0, 2]) / focal, (p[1] - camera.K[1, 2]) / camera.K[1, 1], 1.0])
    aim = middle.copy()
    for _ in range(12):
        pos = T[:3, 3] + T[:3, :3] @ (ray(aim) * depth)
        cover = rim(form, camera, pos, quat).covers((w, h))
        if cover.sum() < 50:
            return None
        yy, xx = np.nonzero(cover)
        aim += middle - [xx.mean() + 0.5, yy.mean() + 0.5]
        depth *= np.clip(np.sqrt(len(xx) / want), 0.7, 1.4)
    return pos, quat


def turned_to(film: Film, i: str, form: Form, f: int, seen: Seen, paint: Paint) -> Seen:
    """The same with the turn that shows the paint where it is. The outline of a round thing leaves the turn open, and one
    that has a bow on top looks almost the same turned to the left and to the right, so all turns are tried that could show
    the paint."""
    axis = geom.quat_to_mat(seen.pose[1])[:, 2]
    tried = []
    for turn in np.radians(np.arange(-90, 91, 1.0)):
        pose = moved(*seen.pose, np.r_[np.zeros(3), turn * axis])
        if known := _paint(film, i, f, pose, np.zeros(6), paint):
            tried.append((known[3], pose))
    for _, pose in sorted(tried, key=lambda one: one[0])[:3]:
        best = fit(film, i, form, f, pose, np.zeros(6), paint=paint, reach=(4.0, 3.0, 2.5))
        if best.print_rms < ALIKE:
            return best
    raise Refused("print_not_seen", f"the print of {i} is not found in frame {f}")


def common_turn(film: Film, i: str, form: Form, poses: dict[int, Pose]) -> tuple[float, float]:
    """rad and its sigma: by how much all of these poses together should turn about the thing's own upright axis to meet the
    outlines best. Paint ties the frames to each other, but where it sits on the thing is only as well known as the turn in
    the frame it was learned from."""
    pull = info = 0.0
    for f, pose in poses.items():
        look = _look(film, i, form, f, pose, between(film, poses, f), 2.5, None, False)
        if look.system is None:
            continue
        rows, residual, weight = look.system
        H, g = rows.T @ (rows * weight[:, None]), -rows.T @ (weight * np.nan_to_num(residual))
        axis = np.r_[np.zeros(3), geom.quat_to_mat(pose[1])[:, 2]]
        others = np.linalg.svd(axis[None])[2][1:].T  # the other five directions follow by themselves
        solved = np.linalg.solve(others.T @ H @ others, np.c_[others.T @ H @ axis, others.T @ g])
        info += axis @ H @ axis - (axis @ H @ others) @ solved[:, 0]
        pull += axis @ g - (axis @ H @ others) @ solved[:, 1]
    return float(pull / max(info, 1e-9)), float(1 / np.sqrt(max(info, 1e-9)))
