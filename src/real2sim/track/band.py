"""What a rubber band carries, read off its width in the picture.

    width   a band that is pulled gets narrower, as its length to the power -`EXPONENT`: its width says how long it is
    pull    and its length how hard it pulls, by the law of `Rope.pull`
    zero    as long as the thing on it touches nothing it carries the whole weight. How far it is stretched then follows from
            its width without a load, which a clip in which it is never slack cannot show

A band that is laid around a bar hangs in two layers. How much wider the near one gets shows in two ways, and each may be off by
a tenth of a millimetre, which is five newtons at 13 kg. It ends before the far one at a thin light line in the dark, and codecs
smear that. And the two outer edges of the band stand against the background, where codecs keep them; but one belongs to the near
layer and one to the far one, so they also move against each other when the thing turns, by what its poses say. The two errors have
nothing to do with each other, so both ways count, and a reading in which they contradict each other is worth less.

Every row is measured where the thing was when that row was read, and an edge is the middle of its step (`hanging.halfway`),
which blur leaves in its place.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from ..contract import Assets, Camera, Poses, Pull, Refused, geom, mesh
from ..register.fit import Lines
from ..scene import hang
from .hanging import Film, halfway

Known = Sequence[float]  # a number and its 1-sigma

# Of width against length, by the letters on a band that gets shorter (first take of Physics-IQ's `weight-on-paper`). Rubber
# that keeps its volume and is alike across and through has 0.5.
EXPONENT = (0.48, 0.011)
THICK = 0.2  # of a layer over its width: 4.5 by 22 mm is a usual size
LAG = 0.1  # of the weight: latex gives back 5 to 15 % less than it took. An estimate, no curve of such a band was found
LOADED = (0.72, 0.97)  # width under a load over the width without one, for a stretch of 2 to 1.07
EVERY = 6  # frames in one reading
ABOVE, TALL = 2.0, 0.03  # px and m over the bar: between them lie the rows that are used
REACH = 3.0  # px around the edge of the mask in which an edge is searched
STANDS_OUT = 0.3  # so much lighter than the dark around it is the line at which the near layer ends
# How far off things may be for several frames, by the drawn band and by three ways to find the poses of one clip: the turn of
# the thing (rad), an outer edge, the line between the layers, and a whole width in all frames alike (px)
TURN, EDGE, LINE, WHOLE = np.radians(0.08), 0.04, 0.09, 0.15


@dataclass(frozen=True)
class Place:
    """The bar in one picture. Places near it are given as m along it and up from its middle."""

    camera: Camera
    middle: np.ndarray
    along: np.ndarray  # to the right in the picture, level as `away` from the camera
    away: np.ndarray
    length: float  # m, up to the hand, where the layers meet

    def pixel(self, at: Any, behind: float = 0.0) -> np.ndarray:
        """(..., 2) px: where places (..., 2) of a layer show that leaves the bar `behind` its middle, m."""
        along, up = np.moveaxis(np.asarray(at, float)[..., None], -2, 0)
        behind = behind * (1 - up / self.length)
        return self.camera.project(self.middle + along * self.along + behind * self.away + up * [0.0, 0.0, 1.0])[0]

    @property
    def leans(self) -> float:
        """How much farther to the right, m along the bar, a place seems to lie for every m that it lies farther away."""
        here, right, behind = self.pixel([0.0, 0.0]), self.pixel([1e-3, 0.0]), self.pixel([0.0, 0.0], 1e-3)
        return float((behind - here)[0] / (right - here)[0])

    @property
    def side(self) -> int:
        """On which the near one of two layers ends last: 1 is to the right in the picture, -1 to the left."""
        return 1 if self.leans < 0 else -1

    def shows(self, pixel: np.ndarray, behind: float) -> np.ndarray:
        """(N, 2) the place of that layer which each pixel (N, 2) shows."""
        at, step = np.zeros((len(pixel), 2)), 1e-3
        for _ in range(4):
            here, right, higher = (self.pixel(at + move, behind) for move in ([0, 0], [step, 0], [0, step]))
            slope = np.stack([right - here, higher - here], -1) / step
            at += np.linalg.solve(slope, (pixel - here)[..., None])[..., 0]
        return at


@dataclass(frozen=True)
class Edges:
    """The two outer edges of a band in one picture, each on its own layer."""

    place: Place
    apart: float  # m along the bar
    near: np.ndarray  # (N, 2) places on the edge of the near layer, one for every row


@dataclass(frozen=True)
class Band:
    """A band around the bar of a thing, in the frames of a clip."""

    film: Film
    poses: Poses
    rope: str
    thing: str
    above: float  # m, from the thing's centre of mass up to the middle of the bar
    radius: float  # m, of the bar
    along: np.ndarray  # (3,) unit, the way of the bar in the thing's frame
    layer: float  # m, thickness of one layer
    layers: int  # 1 or 2
    length: float  # m, from the bar to the hand

    @property
    def deep(self) -> float:
        """m, from the middle of the bar to the outer face of a layer."""
        return self.radius + self.layer if self.layers == 2 else 0.0

    def pose(self, f: int, late: float) -> tuple[np.ndarray, np.ndarray]:
        """Of the thing `late` seconds after the middle of frame f, as it moved since the frame before: no reading may know a
        later one."""
        i = int(np.searchsorted(self.poses.frames, f))
        t, pos, quat = self.poses.t, self.poses.pos[self.thing], self.poses.quat[self.thing]
        if i == 0 or not np.isfinite(pos[i - 1, 0]):
            return pos[i], quat[i]
        steps = 1 + late / (t[i] - t[i - 1])
        return pos[i - 1] + steps * (pos[i] - pos[i - 1]), geom.slerp(quat[i - 1], quat[i], np.array(steps))

    def place(self, f: int) -> Place:
        """The bar when the rows above it were read in frame f."""
        camera, late = self.film.camera, 0.0
        for _ in range(3):
            pos, quat = self.pose(f, late)
            along = geom.quat_to_mat(quat) @ self.along * [1, 1, 0]
            along *= np.sign(along @ camera.T()[:3, 0]) / np.linalg.norm(along)
            away = np.cross([0.0, 0.0, 1.0], along)
            place = Place(camera, pos + [0, 0, self.above], along, away, self.length)
            late = float(self.film.late(place.pixel([[0.0, self.radius]]))[0])
        return place

    def height(self, f: int) -> float:
        """m over the middle of the bar at which the picture ends; 0 when it ends before the first rows that are used."""
        place = self.place(f)
        column, row = place.pixel([0.0, self.radius])
        return float(place.shows(np.array([[column, 1.0]]), 0.0)[0, 1]) if row - ABOVE > 3 else 0.0

    def edges(self, f: int, high: float) -> Edges | None:
        """From the rows up to the height `high`; None when the band is not seen there."""
        place = self.place(f)
        top, bar = place.pixel([[0.0, high], [0.0, self.radius]])[:, 1]
        rows = np.arange(max(top, 1.0), min(bar - ABOVE, self.film.clip.size[1] - 1), 0.5)
        mask = self.film.mask(self.rope, f)[rows.astype(int)]
        rows, mask = rows[mask.any(1)], mask[mask.any(1)]
        if len(rows) < 4:
            return None
        start = {-1: np.median(mask.argmax(1)), 1: mask.shape[1] - np.median(mask[:, ::-1].argmax(1))}
        picture = self.film.picture(f, np.array([start[-1] - 12, rows[0] - 4, start[1] + 12, rows[-1] + 4]).astype(int))
        found = {}
        for way, column in start.items():
            pixel = np.stack([np.full(len(rows), column), rows], -1)
            pixel[:, 0] += way * halfway(picture, _upright(pixel, way), REACH).offset
            found[way] = place.shows(pixel, -self.deep if way == place.side else self.deep)
        apart = found[1][:, 0] - found[-1][:, 0]
        seen = np.isfinite(apart)
        return Edges(place, float(apart[seen].mean()), found[place.side][seen]) if seen.mean() > 0.5 else None

    def light(self, f: int, edges: Edges, far: np.ndarray) -> np.ndarray:
        """(N, len(far)) light in the rows of `edges` as `far`, m, from the near layer's outer edge and half way through its
        thickness: where its other side lies."""
        at = np.stack(np.broadcast_arrays(edges.near[:, :1] - edges.place.side * far, edges.near[:, 1:]), -1)
        pixel = edges.place.pixel(at, self.layer / 2 - self.deep)
        box = np.r_[np.floor(pixel.min((0, 1))) - 4, np.ceil(pixel.max((0, 1))) + 4].astype(int)
        return self.film.picture(f, box).at(pixel).mean(-1)


def _upright(pixel: np.ndarray, way: int) -> Lines:
    """Samples (N, 2) on an edge that goes up and down and has its outside to the right, 1, or to the left, -1."""
    n, none = len(pixel), np.zeros(len(pixel))
    normal = np.tile([float(way), 0.0], (n, 1))
    return Lines(np.zeros((n, 3)), np.zeros((n, 3)), pixel, normal, none, np.zeros(n, int), none > 0, none, none, none)


# --- from the film to widths ------------------------------------------------------------------------


@dataclass(frozen=True)
class Widths:
    """How wide one layer of a band is, m, each with its 1-sigma."""

    frames: tuple[int, int]  # first and last in which nothing else holds the thing
    free: float  # in them
    unsure: float
    spans: np.ndarray  # (R, 2) first and last frame of each reading after them
    wider: np.ndarray  # (R,) how much wider it is there than `free`
    own: np.ndarray  # (R,) of each reading alone
    shift: float  # of `free` against all readings


def around(film: Film, poses: Poses, assets: Assets, touch: float, wide: float, long: float) -> Band:
    """The band of a clip, by the frames up to `touch`; `wide` and `long`, m, without a load."""
    places = {i: x[np.isfinite(x).all(1) & (poses.frames <= touch), 2] for i, x in poses.pos.items()}
    rigid = [i for i, z in places.items() if len(z) and assets.get(i).role == "dynamic" and not assets.get(i).soft]
    rope, thing = hang.body(assets, {i: float(places[i][0] - places[i][-1]) for i in rigid})
    up = np.nanmean(geom.quat_to_mat(poses.quat[thing][poses.frames <= touch])[:, 2], 0)
    under, thick, along = hang.held(mesh.read_obj(assets.visual_path(thing)), up / np.linalg.norm(up))
    if not thick:
        said = f"{thing} has no bar around which {rope} could lie: nothing says how its flat side is turned"
        raise Refused("no_bar", said)
    loop = np.ptp(mesh.read_obj(assets.visual_path(rope)).vertices[:, 1]) > thick
    usual = float(np.mean(LOADED))  # near enough for how thick a layer is and how far up the hand
    layer, up_to = THICK * usual * wide, long * usual ** (-1 / EXPONENT[0])
    return Band(film, poses, rope, thing, under + thick / 2, thick / 2, along, layer, 2 if loop else 1, up_to)


def widths(band: Band, frames: np.ndarray, touch: float, wide: float) -> Widths:
    """In the `frames`, of which those up to `touch` are free. No number of a reading rests on a later frame."""
    heights = [high for f in frames if f <= touch and (high := band.height(f))]
    if not heights:
        raise Refused("nothing_hangs_free", f"no frame up to {touch} shows {band.rope} above {band.thing}")
    high = min(float(np.median(heights)), band.radius + TALL)
    edges = {int(f): seen for f in frames if (seen := band.edges(f, high))}
    before = {f: seen for f, seen in edges.items() if f <= touch}
    after = readings(edges, int(np.floor(touch)) + 1, int(frames[-1]))
    if not before or not after:
        raise Refused(
            "band_not_seen",
            f"both edges of {band.rope} show in {len(before)} frames up to {touch}, later in {len(after)} readings",
        )

    place, count = edges[max(before)].place, len(before)
    scale = float(np.diff(place.pixel([[0.0, 0.0], [1e-3, 0.0]])[:, 0])[0]) / 1e-3  # px/m
    apart = np.array([seen.apart for seen in before.values()])
    free = float(np.average(apart, weights=[len(seen.near) for seen in before.values()]))
    lasts = np.hypot(2 * band.deep * TURN, EDGE * np.sqrt(2) / scale)
    thicker = (
        2 * THICK if band.layers == 2 else 0.0
    )  # what gets wider gets thicker, and that shows at the sides of both layers
    each = [
        np.array([(s.apart - free) / (1 + thicker * abs(s.place.leans)) for s in some.values()])
        for some in after.values()
    ]
    wider = np.array([some.mean() for some in each])
    own = np.array([np.hypot(some.std() / np.sqrt(len(some)), lasts) for some in each])
    shift = np.hypot(apart.std() / np.sqrt(count), lasts)
    if band.layers == 2:
        free = layer_width(band, before, wide)
        line, off = np.array([layer_width(band, some, wide) for some in after.values()]) - free, LINE / scale
        trust = off**2 / (off**2 + lasts**2)  # in the edges, by the sigmas of both
        beyond = np.abs(line - wider) / np.sqrt(own**2 + shift**2 + 2 * off**2)  # so far do they contradict each other
        wider = trust * wider + (1 - trust) * line
        own = np.hypot(trust * own, (1 - trust) * off) * np.maximum(beyond, 1)
        shift = np.hypot(trust * shift, (1 - trust) * off)
    return Widths((min(before), max(before)), free, WHOLE / scale, np.array(list(after)), wider, own, float(shift))


def readings(edges: Mapping[int, Edges], first: int, last: int) -> dict[tuple[int, int], dict[int, Edges]]:
    """The edges in every `EVERY` frames from `first` on, under the first and the last of these, if most of them show the band."""
    starts = range(first, max(last - EVERY + 2, first + 1), EVERY)
    spans = zip(starts, [*(start - 1 for start in starts[1:]), last])
    found = {(a, b): {f: seen for f, seen in edges.items() if a <= f <= b} for a, b in spans}
    return {span: some for span, some in found.items() if len(some) > (span[1] - span[0] + 1) / 2}


def layer_width(band: Band, edges: Mapping[int, Edges], wide: float) -> float:
    """m, of the near layer in these frames taken together: from its outer edge to the light line at which it ends."""
    far = np.arange(LOADED[0] * wide - 2e-3, LOADED[1] * wide + 2e-3, 5e-5)  # the line has dark on both sides
    light = np.nanmean(np.concatenate([band.light(f, seen, far) for f, seen in edges.items()]), 0)
    peaks, about = find_peaks(light, prominence=STANDS_OUT * light.min())
    if not len(peaks):
        said = f"nothing in frames {min(edges)} to {max(edges)} shows where the near layer of {band.rope} ends before the far one"
        raise Refused("band_not_seen", said)
    best = about["prominences"].argmax()
    top, height = peaks[best], about["prominences"][best]
    line = np.abs(far - far[top]) < 6e-4
    return float(np.average(far[line], weights=np.clip(light[line] - light[top] + height, 0, None)))


# --- from widths to the pull ------------------------------------------------------------------------


@dataclass(frozen=True)
class Rubber:
    """What says how the pull of a band follows from its width."""

    free: float  # m, its width while it alone held the thing
    lift: float  # upward acceleration of the thing then, over g
    wide: float  # m, its width without a load
    exponent: float
    stiffer: float  # pull lost while it is let go over the pull that it would lose at rest

    @property
    def full(self) -> float:
        """`_pulls` under the whole weight."""
        return _pulls((self.wide / self.free) ** (1 / self.exponent)) / (1 + self.lift / self.stiffer)

    @property
    def stretch(self) -> float:
        """Length over the length without a load under the whole weight."""
        return float(max(np.roots([1, -self.full, 0, -1]).real))

    def share(self, wider: np.ndarray) -> np.ndarray:
        """Pull over the weight when it is `wider`, m, than `free`."""
        longer = (self.wide / (self.free + wider)) ** (1 / self.exponent)
        return 1 - self.stiffer * (1 - _pulls(longer) / self.full)

    def sigma(self, value: Callable[[Rubber], float], unsure: Mapping[str, float]) -> float:
        """Of a value that follows from these numbers, by the sigma of each."""
        moved = (replace(self, **{name: getattr(self, name) + s}) for name, s in unsure.items())
        return float(np.linalg.norm([value(other) - value(self) for other in moved]))


def _pulls(longer: np.ndarray) -> np.ndarray:
    """The law of `Rope.pull`, up to a factor."""
    return longer - longer**-2


def lifted(poses: Poses, thing: str, first: int, last: int) -> float:
    """Upward acceleration over g in these frames: of a parabola through the places in them."""
    some = (poses.frames >= first) & (poses.frames <= last) & np.isfinite(poses.pos[thing][:, 2])
    return 2 * float(np.polyfit(poses.t[some] - poses.t[some].mean(), poses.pos[thing][some, 2], 2)[0]) / geom.GRAVITY


def read(
    film: Film, poses: Poses, assets: Assets, touch: float, wide: Known, long: Known, stiffer: Known
) -> tuple[Pull, dict[str, Any]]:
    """`touch`: the frame of the first contact. `wide` and `long`: m, the band without a load, from the bar to the hand.
    `stiffer`: as in `Rubber`."""
    band = around(film, poses, assets, touch, wide[0], long[0])
    seen = widths(band, poses.frames[np.isfinite(poses.pos[band.thing]).all(1)], touch, wide[0])
    if not seen.free < wide[0]:
        said = f"{1e3 * seen.free:.1f} mm wide under its load and {1e3 * wide[0]:.1f} without it"
        raise Refused("another_band", f"{band.rope} would be {said}")
    if np.abs(seen.wider).max() < 3 * np.hypot(seen.shift, seen.own.min()):
        raise Refused("band_does_not_change", f"{band.rope} stays as wide as it was: that says nothing of its load")

    first, last = seen.frames
    hung = lifted(poses, band.thing, min(first, last - EVERY + 1), last)
    rubber = Rubber(seen.free, hung, wide[0], EXPONENT[0], stiffer[0])
    unsure = {"free": seen.unsure, "wide": wide[1], "exponent": EXPONENT[1], "stiffer": stiffer[1]}
    stretch, off = rubber.stretch, rubber.sigma(lambda r: r.stretch, unsure)
    pull = Pull(
        band.rope,
        band.thing,
        free=seen.frames,
        stretch=(stretch, off),
        length=(long[0] * stretch, float(np.hypot(long[1] * stretch, long[0] * off))),
        frames=seen.spans,
        share=rubber.share(seen.wider),
        lift=np.array([lifted(poses, band.thing, a, b) for a, b in seen.spans]),
        sigma=np.abs(rubber.share(seen.wider + seen.own) - rubber.share(seen.wider)),
        factor=rubber.sigma(lambda r: float(np.log(1 - r.share(0.02 * r.free))), unsure),
        shift=float(np.abs(rubber.share(seen.shift) - rubber.share(0.0))),
        lag=LAG,
    )
    told = {"width_mm": 1e3 * np.r_[seen.free, seen.free + seen.wider], "share": pull.share, "stretch": pull.stretch}
    return pull, {"layers": band.layers} | {name: np.round(value, 3).tolist() for name, value in told.items()}
