"""A rigid thing of any shape in the frames of a clip: found by its outline and by paint that is known to be on it.

Every frame is measured alone: the frames around it only say where to start and how fast the thing is, because a rolling shutter sees
every picture row at its own time. The outline of a round thing says nothing about its turn; a print does, and so does whatever sticks
out of it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import pairwise
from typing import Any, Literal

import cv2
import numpy as np
from scipy.special import ndtr

from ..contract import Camera, Clip, Masks, Refused, geom
from ..register.fit import LINE_SIGMA, Found, Lines, Picture, moved, pose_rows, search, slopes, solve, weights
from .rim import Form, Look, through

Pose = tuple[np.ndarray, np.ndarray]  # position (3,), quaternion (4,)
# What tells where an outline is: the light of the picture alone; the mask alone, for things whose edge the picture does not show well; or the
# light within a few px of the mask, and the mask where the light says nothing
By = Literal["picture", "mask", "both"]

LINEAR = geom.srgb_to_linear(np.arange(256) / 255).astype(np.float32)
STILL = 1e-5  # m, rad: a fit that moves less is done
AWAY = 4.0  # px: masks are right within this
CLOSE = 2.5  # px between the outline of a mask and another mask that touches it
HIDDEN = 1.0  # px, by which a thing has to be hidden to be seen as such
CLEAR = 8.0  # px along the outline: what is this close to something hidden may be the edge of what hides it
DOWN = -0.3  # z of the outward normal below which a side is an underside, which sinks into a soft thing first
SOFTEN = 0.7  # px, blur of the picture before lines are searched
PRINT_BLUR, PRINT_WIDE = 0.8, 6.0  # px: paint is what lies between these two blurs, broad shading is not
PRINT_SIGMA = 0.07  # px: the paint is never taken to be placed better than this
SIZE = 0.0035  # relative error of the thing's size: moves it along the ray, whatever the frame
FORM = np.r_[np.full(3, 2e-4), np.full(3, np.radians(0.3))]  # m, rad: what a wrong form of the mesh may do to a pose
MASK_SIGMA = 1.5  # px: how far a whole piece of a mask's outline may be off
MASK_REACH = 10.0  # px: a mask has one edge only, so it may be far away
BEYOND = 2.0  # px from the outline of the mask: a step in the light that is further away belongs to something else
# px: an edge of the picture is looked for so far from the mask's outline, and then again from where it was found
BESIDE_MASK = 3.0, 2.0
FAINT = 4.0  # px of smear across it, beyond which a crease is not trusted
ROUND = 4.0  # radii: in a longer smear no place at the side of something round is covered for half of the time
CORNER = 2.0  # px of smear along it, beyond which a corner is not trusted
RAMP = 3.0  # px: beside a step the light may change evenly over so much on both sides
SPREADS = 0.7 * 1.12 ** np.arange(10)  # px, sigmas of a step in a picture that is blurred by `SOFTEN` and by its lens
SMEARS = np.array([0, 1.5])  # px, by which it is blurred besides, the nearer of the two; in a longer smear it is lost
FINE = 0.25  # px between the places at which a step is tried
STREAK = 0.3  # of a smear: how far a mask may reach beyond the thing at both of its ends, or fall short of it
STEP_SIGMA = 0.3  # px: how far a clear step may be off, because paint ends before the edge does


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
    soft: bool = True  # something soft is there: it closes around what stands on it and hides its underside
    pictures: np.ndarray | None = field(
        default=None, repr=False
    )  # the frames up to `last`, when somebody has read them already
    _kept: dict = field(default_factory=dict, repr=False)  # the pictures of the frame that was asked for last

    def __post_init__(self) -> None:
        if self.clip.static_camera is False or np.asarray(self.camera.T_world_cam).ndim != 2:
            raise Refused("moving_camera", "one still camera is needed")
        if not tuple(self.masks.size) == tuple(self.clip.size) == tuple(self.camera.size):
            raise Refused("sizes_differ", f"clip {self.clip.size}, masks {self.masks.size}, camera {self.camera.size}")
        if self.pictures is None:
            self.pictures = self.clip.read(0, self.last + 1)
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
        return self.pictures[f, y0:y1, x0:x1], (x0, y0)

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
        return bool(np.array_equal(self.pictures[f, ::4, ::4], self.pictures[g, ::4, ::4]))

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


def fit(film: Film, i: str, shape: Look, f: int, pose: Pose, speed: np.ndarray, *, paint: Paint | None = None,
        reach: Iterable[float] = (4.0, 2.5, 2.5), steps: int = 2, free: np.ndarray | None = None,
        by: By = "picture", change: np.ndarray | None = None) -> Seen:  # fmt: skip
    """The pose of thing i in frame f, from one that is right within some px. `free` (6, M): the directions in which it may
    change; None: all. `change`: m/s^2 and rad/s^2, of the speed while the picture is read."""
    free = np.eye(6) if free is None else free
    reach = tuple(reach)
    for distance in reach:
        for _ in range(steps):
            seen = look(film, i, shape, f, pose, speed, distance, paint, by, change)
            if seen.system is None:
                break
            rows, residual, weight = seen.system
            delta, _ = solve(rows @ free, residual, weight)
            pose = moved(*pose, free @ delta)
            if np.abs(free @ delta).max() < STILL:
                break
    seen = look(film, i, shape, f, pose, speed, reach[-1], paint, by, change)
    ok = seen.found.ok
    info = np.zeros((6, 6))
    if seen.system is not None:
        rows, _, weight = seen.system
        info = rows.T @ (rows * weight[:, None]) * ((LINE_SIGMA / MASK_SIGMA) ** 2 if by == "mask" else 1)
    rms = float(np.sqrt(np.mean(np.clip(seen.found.offset[ok], -1, 1) ** 2))) if ok.any() else np.inf
    return Seen(
        pose, info, float(ok.mean()) if len(ok) else 0.0, rms, int(ok.sum()), seen.print_rms, seen.lines, seen.found
    )


@dataclass
class Sight:
    """A thing drawn at some pose beside what the frame shows."""

    lines: Lines
    found: Found
    weight: np.ndarray  # (N,) 1/px^2 of every sample of `lines`
    print_rms: float
    system: tuple[np.ndarray, np.ndarray, np.ndarray] | None  # rows, residual and weight of outline and paint


def look(
    film: Film,
    i: str,
    shape: Look,
    f: int,
    pose: Pose,
    speed: np.ndarray,
    reach: float,
    paint: Paint | None = None,
    by: By = "picture",
    change: np.ndarray | None = None,
) -> Sight:
    """Where the lines of thing i are in frame f, within `reach` px of where they are drawn for this pose."""
    lines, smear, vague = _in_time(film, shape.lines(film.camera, *pose), pose, speed, change)
    # Only the light alone takes a crease beside the outline for the outline
    alone = (lines.room > 1.5 * reach) | (~lines.crease & (by != "picture"))
    shown = ~_covered(film, i, f, lines, by) & alone
    lines, smear, vague = lines[shown], smear[shown], vague[shown]
    if not len(lines):
        return Sight(lines, Found(np.zeros(0), np.zeros(0), np.zeros((0, 3)), np.zeros(0)), np.zeros(0), np.nan, None)
    found = _edges(film, i, f, lines, smear, reach, by)
    if by != "picture":
        seen = ~_behind(film, i, f, lines, found)
        lines, smear, vague = lines[seen], smear[seen], vague[seen]
        found = Found(*(getattr(found, name)[seen] for name in Found.__dataclass_fields__))
    found.doubt = np.maximum(found.doubt, MASK_SIGMA * vague)
    own, certain = pose_rows(film.camera, lines, *pose), weights(lines, found)
    if by == "both":
        streak = smear * np.minimum(found.doubt / MASK_SIGMA, 1) ** 2 * ~lines.crease  # as far as the mask has the word
        left, share = _left_over(own, streak, found.offset, certain)
        found.offset, certain = found.offset - share * streak, certain * _fair(left)
        own = _without(streak, certain, own)
    else:
        certain = certain * _fair(found.offset)
    rows, residual, weight = [own], [-found.offset], [certain]
    left = np.nan
    if paint is not None and (known := painted(film, i, f, pose, speed, paint)):
        for table, part in zip((rows, residual, weight), known[:3]):
            table.append(part)
        left = known[3]
    if found.ok.sum() < 12:
        return Sight(lines, found, certain, left, None)
    return Sight(lines, found, certain, left, tuple(np.concatenate(table) for table in (rows, residual, weight)))


def _edges(film: Film, i: str, f: int, lines: Lines, smear: np.ndarray, reach: float, by: By) -> Found:
    """Where frame f shows each sample: a crease where the light changes most, an outline as `by` says."""
    light = lambda some: film.picture(f, _around(some, reach))
    outline = {
        "picture": lambda some: halfway(light(some), some, reach),
        "mask": lambda some: halfway(film.outline(i, f), some, reach),
        "both": lambda some: _beside_mask(film, i, f, some, smear[~lines.crease], reach),
    }[by]
    kinds = ((~lines.crease, outline), (lines.crease, lambda some: search(light(some), some, reach)))
    parts = [(np.flatnonzero(those), way(lines[those])) for those, way in kinds if those.any()]
    order = np.argsort(np.concatenate([rows for rows, _ in parts]))
    return Found(
        *(np.concatenate([getattr(one, name) for _, one in parts])[order] for name in Found.__dataclass_fields__)
    )


def _around(lines: Lines, reach: float) -> np.ndarray:
    """(4,) px, the part of a picture that a search looks at."""
    return np.r_[np.floor(lines.pixel.min(0) - reach - 8), np.ceil(lines.pixel.max(0) + reach + 8)].astype(int)


def _beside_mask(film: Film, i: str, f: int, lines: Lines, smear: np.ndarray, reach: float) -> Found:
    """`step` in the light, but only close to the outline of the mask, so that no edge of something else is taken for it. The better the light
    shows its place, the less has the mask to say."""
    rough = _either(*(halfway(film.outline(i, f), lines, far) for far in (reach, MASK_REACH)))
    away, doubt = np.nan_to_num(rough.offset), np.full(len(lines), np.inf)
    for near in BESIDE_MASK:
        there = replace(lines, pixel=lines.pixel + away[:, None] * lines.normal)
        further, doubt = step(film.picture(f, _around(there, near + 2)), there, smear, near)
        away = away + further
    trust = MASK_SIGMA**2 / (MASK_SIGMA**2 + doubt**2) * (np.abs(away - rough.offset) < BEYOND)
    offset = np.where(rough.ok, rough.offset + trust * (away - rough.offset), np.nan)
    return Found(offset, rough.confidence, rough.change, MASK_SIGMA * np.sqrt(1 - trust))


def step(picture: Picture, lines: Lines, smear: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """(N,) px, where the light steps from one side of an outline to the other, within `reach` of every sample, and how far that may be off:
    infinite, and 0 px, where there is none. The light may change evenly on both sides besides, as it does towards the rim of a ball and in the
    shadow under it. `smear`: (N,) px, how far the outline goes across itself while the shutter is open."""
    offset, doubt = np.zeros(len(lines)), np.full(len(lines), np.inf)
    kind = np.where(smear < SMEARS[-1] + 1, np.abs(smear[:, None] - SMEARS).argmin(1), -1)
    for k in set(kind.tolist()) - {-1}:
        some, (across, places, columns) = np.flatnonzero(kind == k), _steps(float(SMEARS[k]), reach)
        light = picture.at(lines.pixel[some, None] + across[None, :, None] * lines.normal[some, None]).astype(float)
        seen = np.isfinite(light).all((1, 2))
        light = np.where(seen[:, None, None], light - light[:, :1], 0)
        like = lambda light, columns: (np.tensordot(light, columns, axes=(1, -2)) ** 2).sum((1, -1))
        sharp = like(light[::3], columns).max(2).sum(0).argmax()  # one lens has drawn them all
        left = (light**2).sum((1, 2))[:, None] - like(light, columns[sharp])
        best, row = np.clip(left.argmin(1), 1, len(places) - 2), np.arange(len(some))
        low, least, high = (np.maximum(left[row, best + d], 1e-9) for d in (-1, 0, 1))
        bend = np.maximum(low - 2 * least + high, 1e-12)
        spare = 3 * np.ptp(across) / (2 * SPREADS[0]) - 5  # independent numbers that the step leaves over
        found = seen & (least <= np.minimum(low, high))
        offset[some] = np.where(found, places[best] + FINE * (low - high) / (2 * bend), 0.0)
        doubt[some] = np.where(found, np.hypot(FINE * np.sqrt(2 * least / spare / bend), STEP_SIGMA), np.inf)
    return offset, doubt


@cache
def _steps(smear: float, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """px across an outline (K,), the places (C,) at which it may be, and for every sharpness and place (S, C, K, 4) the orthonormal columns of
    whatever two ramps look like that meet in such a step there."""
    half = round((max(RAMP, reach + 1) + smear / 2) / FINE)
    across, places = np.arange(-half, half + 1) * FINE, np.arange(-round(reach / FINE), round(reach / FINE) + 1) * FINE
    away = across - places[:, None]
    open_, spread = np.linspace(-0.5, 0.5, 2 * int(smear) + 1) * smear, SPREADS[:, None, None, None]
    beyond = (away[..., None] - open_) / spread
    outer = ndtr(beyond)
    rises = spread * (beyond * outer + np.exp(-(beyond**2) / 2) / np.sqrt(2 * np.pi))  # a ramp that begins at the step
    outer, rises = outer.mean(-1), rises.mean(-1)
    return across, places, np.linalg.qr(np.stack([1 - outer, away - rises, outer, rises], -1))[0]


def _either(one: Found, other: Found) -> Found:
    """What the first has found, and what the second has where the first has nothing."""
    pick = lambda a, b: np.where(one.ok[:, None] if a.ndim > 1 else one.ok, a, b)
    return Found(*(pick(getattr(one, name), getattr(other, name)) for name in Found.__dataclass_fields__))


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


def _left_over(
    rows: np.ndarray, streak: np.ndarray, offset: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, float]:
    """(N,) px: how far off the samples stay when the thing goes where most of them want it. The two upright edges of a box that stands too far
    to the right are few beside all the others, and right. And the share of its smear by which the mask is too large at both ends: a network
    takes the whole streak of something bright for the thing, and of something dark none of it."""
    rows, known = np.c_[rows, streak], np.diag(np.r_[np.zeros(6), 1 / STREAK**2])
    left, best, fair = offset, np.zeros(7), 1.0
    for _ in range(3):
        best = solve(rows, -offset, weight * fair, prior=(known, np.zeros(7)))[0]
        left = offset - rows @ best
        fair = _fair(left)
    return left, float(best[6])


def _without(streak: np.ndarray, weight: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Rows whose squares, with these weights, are those of `rows` when nobody knows how much of its streak the mask holds."""
    size = float(weight @ streak**2)
    share = (1 - 1 / np.sqrt(1 + STREAK**2 * size)) / max(size, 1e-9)
    return rows - share * np.outer(streak, (weight * streak) @ rows)


def _flow(film: Film, local: np.ndarray, pose: Pose, speed: np.ndarray) -> np.ndarray:
    """(N, 2) px/s: how places (N, 3) of the thing move through the picture."""
    arm = local @ geom.quat_to_mat(pose[1]).T
    velocity = speed[:3] + np.cross(speed[3:], arm)
    across = [np.broadcast_to(np.eye(2)[k], (len(local), 2)) for k in (0, 1)]
    return np.stack([(slopes(film.camera, arm + pose[0], n) * velocity).sum(1) for n in across], -1)


def _in_time(
    film: Film, lines: Lines, pose: Pose, speed: np.ndarray, change: np.ndarray | None
) -> tuple[Lines, np.ndarray, np.ndarray]:
    """The samples where they are seen: each at the time at which its row was read, and halfway through its smear. What is straight has its
    middle there. What is round and goes along itself covers the places at its rim for a moment only and looks narrower. Second (N,) px, how far
    each goes across itself. A corner is hardly found in a smear, nor is a crease among the pattern beside it: those come third, (N,) bool."""
    if not len(lines) or not (np.any(speed) or change is not None):
        return lines, np.zeros(len(lines)), np.zeros(len(lines), bool)
    flow = _flow(film, lines.local, pose, speed)
    bow = 0.0 if change is None else _flow(film, lines.local, pose, change)
    pixel = lines.pixel
    for _ in range(2):
        late = film.late(pixel)[:, None]
        pixel = lines.pixel + flow * late + bow * late**2 / 2
    across = (flow * lines.normal).sum(1)
    along = np.sqrt(np.maximum((flow**2).sum(1) - across**2, 0))
    exposure, corner = film.clip.exposure_s or 0.0, np.isinf(lines.bend)
    bend = np.where(corner, 0, lines.bend)
    lost = np.where(corner, along * exposure > CORNER, np.abs(bend) * along * exposure > ROUND)
    open_ = np.linspace(-0.5, 0.5, 9) * exposure
    rim = across[:, None] * open_ - np.where(lost, 0, bend * along**2)[:, None] * open_**2 / 2
    faint = lines.crease & (np.abs(across) * exposure > FAINT)
    seen = replace(lines, pixel=pixel + np.median(rim, 1)[:, None] * lines.normal)
    return seen, np.abs(across) * exposure, lost | faint


def _behind(film: Film, i: str, f: int, lines: Lines, found: Found) -> np.ndarray:
    """(N,) bool: the mask ends before the thing does, right where another one begins. A thing that stands in front of it hides so little there that
    `_covered` does not see it."""
    short = np.nan_to_num(found.offset) < -HIDDEN
    next_to = lines.pixel + (np.nan_to_num(found.offset) + CLOSE)[:, None] * lines.normal
    return short & np.any([film.shows(o.id, f, next_to) for o in film.masks.objects if o.id != i] or [False], 0)


def _covered(film: Film, i: str, f: int, lines: Lines, by: By) -> np.ndarray:
    """(N,) bool: something else is in front of the outline here or may be, or the picture ends."""
    outer, inner = lines.pixel + AWAY * lines.normal, lines.pixel - AWAY * lines.normal
    edge = np.array(film.clip.size) - 3
    bad = ((lines.pixel < 3) | (lines.pixel > edge)).any(1)
    for o in film.masks.objects:
        if o.id == i:
            continue
        bad |= film.shows(o.id, f, inner)
        if (
            film.soft
        ):  # what hangs in front of it, what may close around its underside, and for a soft thing any neighbour
            beside = film.shows(o.id, f, outer)
            bad |= beside & ((by == "mask") | (o.role in ("background", "drawn")) | (lines.outward[:, 2] < DOWN))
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


def painted(film: Film, i: str, f: int, pose: Pose, speed: np.ndarray, paint: Paint):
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


def known(film: Film, pose: Pose, info: np.ndarray, turn: float = 0.0, size: float = SIZE) -> np.ndarray:
    """(6, 6) for `Poses.info`: what the picture says, less what the mesh may be wrong by. A wrong size (relative) makes the thing seem
    nearer or farther, the same in all frames. `turn`: rad, by how much the print may sit elsewhere on the thing."""
    ray, axis = pose[0] - film.camera.T(0)[:3, 3], geom.quat_to_mat(pose[1])[:, 2]
    off = np.diag(FORM**2)
    off[3:, 3:] += turn**2 * np.outer(axis, axis)
    off[:3, :3] += size**2 * np.outer(ray, ray)
    out = np.linalg.inv(np.linalg.pinv(info, rcond=1e-12, hermitian=True) + off)
    return 0.5 * (out + out.T)


# --- through the frames ----------------------------------------------------------------------------


def approach(
    film: Film, i: str, shape: Look, start: tuple[int, Pose], frames: range, paint: Paint | None = None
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
            poses[f] = fit(film, i, shape, f, guess, speed, paint=paint, reach=(6.0, 2.5)).pose
    return poses


def refine(film: Film, i: str, shape: Look, poses: dict[int, Pose], paint: Paint | None = None) -> dict[int, Seen]:
    """Every frame once more, alone, with the speed that the poses of its neighbours give."""
    out: dict[int, Seen] = {}
    for f in sorted(poses):
        if f - 1 in out and film.same(f, f - 1):
            out[f] = out[f - 1]
        else:
            out[f] = fit(film, i, shape, f, poses[f], between(film, poses, f), paint=paint, reach=(2.5, 2.5))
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
