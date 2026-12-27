"""What gives a drawn picture away beside a filmed one, in the numbers the gates use.

A `Side` is the film or the drawing. Every number is measured on both by the same function, and what counts is the
difference: a flaw of the measuring is the same on both. Lengths in pixels hold for a picture 1280 wide and grow with
it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, lru_cache

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from ..contract import Assets, Camera, Masks, geom, mesh
from . import soft
from .motion import Motion

STILL = 12  # pictures that a picture at rest is the median of
STEP = 15, 8  # levels between body and background that an outline needs: of brightness, of colour
FLAT = 0.97  # cosine: triangles of a hull that belong to one face
SLOW, FAST = 4.0, 12.0  # px in a frame: what is slower than the first shows no smear, and than the second no bend
# How fast a thing moves in the middle one of five frames, and how much faster from frame to frame. Three frames are
# not enough: a block that falls doubles its speed from one to the next, and would seem 14 % too fast.
SPEED, GAIN = np.array([1, -8, 0, 8, -1]) / 12, np.array([-1, 16, -30, 16, -1]) / 12
EXPOSURE_KNOWN, READOUT_KNOWN = 0.07, 0.15  # one sigma, as a share and in frames; less well known is not known


@dataclass(frozen=True)
class Face:
    body: str
    name: str  # top, front, left, right
    color: np.ndarray  # (3,) mean, display levels
    light: np.ndarray  # (3,) mean, linear


@dataclass(frozen=True, eq=False)
class Side:
    """The film, or the drawing. The rows of its motion are the frames of the clip, all of them; its pictures may be
    fewer."""

    motion: Motion
    read: Callable[[np.ndarray], np.ndarray]  # frames of the clip -> (n, H, W, 3) uint8
    before: np.ndarray  # frames with a picture, before anything moves on either side
    during: np.ndarray  # and while something does
    after: np.ndarray  # and when everything is at rest on both

    @property
    def shape(self) -> tuple[int, int]:
        return self.motion.camera.size[1], self.motion.camera.size[0]

    @property
    def px(self) -> float:
        return self.motion.camera.size[0] / 1280

    @cached_property
    def standing(self) -> np.ndarray | None:
        """(H, W, 3) float32, display levels: the picture before anything moves, without noise."""
        return self._still(self.before)

    @cached_property
    def fallen(self) -> np.ndarray | None:
        return self._still(self.after)

    def _still(self, frames: np.ndarray) -> np.ndarray | None:
        if len(frames) < 3:
            return None
        return np.median(self.read(frames[:: -(-len(frames) // STILL)]), 0).astype(np.float32)

    @cached_property
    def shown(self) -> tuple[np.ndarray, dict[int, tuple[str, str]]]:
        """Which face of which body each pixel shows before anything moves."""
        return faces(self.motion, 0)

    def grown(self, mask: np.ndarray, pixels: float) -> np.ndarray:
        size = 2 * max(1, round(pixels * self.px)) + 1
        return cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0


def light(levels: np.ndarray) -> np.ndarray:
    return geom.srgb_to_linear(levels / 255)


Numbers = dict[str, float | None]  # None: these pictures do not show it, which passes no gate


def compare(real: Side, drawn: Side, masks: Masks, assets: Assets, frames: np.ndarray) -> tuple[Numbers, list[str]]:
    """Every number of the drawing beside the film's, and a line for people about each. `frames`: those that were
    drawn."""
    blocks, driver, open_view = _ever(real, drawn, masks)
    said: list[str] = []
    out: Numbers = {}

    def both(name: str, of: Callable[[Side], float | None]) -> tuple[float | None, float | None]:
        values = of(real), of(drawn)
        out.update({f"real/{name}": values[0], f"drawn/{name}": values[1]})
        return values

    def off(name: str, value: float | None) -> None:
        out[name] = None if value is None or not np.isfinite(value) else float(value)

    # things that move fast
    film, drawing = shutter(real, background(real, real, driver)), shutter(drawn, background(drawn, real, driver))
    pair = both("exposure_frames", lambda s: (film if s is real else drawing).exposure)
    off("shutter_off_share", abs(pair[1] / pair[0] - 1) if None not in pair else None)
    pair = both("readout_frames", lambda s: (film if s is real else drawing).readout)
    off("readout_off_share", abs(pair[1] - pair[0]) / max(abs(pair[0]), 0.25) if None not in pair else None)
    for name, x in (("film", film), ("drawing", drawing)):
        if x.exposure is not None:
            bend = (
                "too little bend to see the readout"
                if x.readout is None
                else f"readout {x.readout:.2f} ± {x.error:.2f} frames"
            )
            said.append(
                f"{name}: shutter open for {x.exposure:.2f} frames, {bend}; from {x.edges} outlines, {x.rows} rows"
            )

    # things at rest
    standing = real.standing is not None and drawn.standing is not None
    out |= dict.fromkeys(("face_colour_off", "top_front_off", "edge_sigma_off_px", "edge_colour_off_px"))
    out["background_blur_off_share"] = None
    if standing:
        colour = [{(f.body, f.name): f for f in colours(s, s.grown(driver, 3))} for s in (real, drawn)]
        pairs = {k: (f, colour[1][k]) for k, f in colour[0].items() if k in colour[1]}
        if pairs:
            off("face_colour_off", max(np.abs(a.color - b.color).max() for a, b in pairs.values()))
            off("top_front_off", _shine(pairs))
            for (body, name), (a, b) in pairs.items():
                said.append(f"{body} {name}: film {_rgb(a.color)}, drawing {_rgb(b.color)}")
        needs = softer(real, drawn, real.grown(driver, 8))
        found = [soft.together([n[k] for n in needs.values() if n[k] is not None]) for k in (0, 1)]
        for name, need in zip(("edge_sigma_off_px", "edge_colour_off_px"), found):
            off(name, None if need is None else abs(soft.pixels(need[0])) / real.px)
        said += _softness(needs, found)
        sharper = background_blur(real, drawn, open_view)
        off("background_blur_off_share", abs(sharper - 1) if sharper else None)

    # light on the table
    out |= dict.fromkeys(("table_light_off", "table_light_near_off", "shadow_off"))
    if standing and real.fallen is not None and drawn.fallen is not None:
        top = table(real.motion.camera, assets)
        still = open_view & ~top
        still = still if still.mean() > 0.02 else open_view & ~real.grown(blocks, 200)
        maps = [ratio(s, open_view, still) for s in (real, drawn)]
        wrong, strip = np.abs(maps[0] - maps[1]), below(real)
        for name, where in (("table_light_off", open_view & top), ("table_light_near_off", open_view & top & strip)):
            off(name, wrong[where].mean(0).max() if where.sum() > 100 else None)
        # beside the things only: below them the table mirrors them
        dark = open_view & top & ~strip & (maps[0].mean(-1) < 0.9)
        out["shadow_px"] = float(dark.sum() / real.px**2)
        if out["shadow_px"] >= 300:
            left = [m[dark].mean(0) for m in maps]
            off("shadow_off", np.abs(left[0] - left[1]).max())
            said.append(
                f"shadow of the standing things: film leaves {_shares(left[0])} of the light, drawing {_shares(left[1])}"
            )

    share = driver_off(real, drawn, masks, frames, blocks)
    out["driver_px"] = float(driver.sum())
    off("driver_off_share", None if share is None else share.max())
    return out, said


def _softness(needs: dict[tuple[str, str], tuple[Need, Need | None]], found: list[Need | None]) -> list[str]:
    def px(need: Need | None) -> str:
        return "-" if need is None else f"{soft.pixels(need[0]):+.2f}"

    def known(need: Need | None) -> str:
        return "cannot be told" if need is None else f"{px(need)} px ({need[0]:+.2f} ± {need[1]:.2f} px²)"

    return [
        f"outlines: the blur the drawing needs to look like the film {known(found[0])}, its colour {known(found[1])}",
        "each: " + ", ".join(f"{body} {side} {px(g)} / {px(c)}" for (body, side), (g, c) in needs.items()),
    ]


def _rgb(color: np.ndarray) -> str:
    return " ".join(f"{x:.0f}" for x in color)


def _shares(color: np.ndarray) -> str:
    return " / ".join(f"{x:.2f}" for x in color)


def _shine(pairs: dict[tuple[str, str], tuple[Face, Face]]) -> float | None:
    """How far the top of the darkest body is from where the film has it, against its front, in linear light."""
    fronts = {body: name for name in ("right", "left", "front") for body, its in pairs if its == name}
    tops = [body for body, name in pairs if name == "top" and body in fronts]
    if not tops:
        return None
    dark = min(tops, key=lambda body: pairs[body, fronts[body]][0].light.sum())
    film, drawing = (pairs[dark, "top"][k].light - pairs[dark, fronts[dark]][k].light for k in (0, 1))
    return float(np.abs(film - drawing).max())


def _ever(real: Side, drawn: Side, masks: Masks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, W) bool each: where a body ever is on either side, where the driver ever is, and what of the background
    nothing touches."""
    blocks, driver = np.zeros(real.shape, bool), np.zeros(real.shape, bool)
    for side in (real, drawn):
        blocks |= covered(side.motion, np.arange(0, len(side.motion.t), 2))
    for role, ever in (("dynamic", blocks), ("driver", driver)):
        for body in masks.ids(role):
            ever |= masks.mask(body).any(0)
    return blocks, driver, ~real.grown(blocks, 7) & ~real.grown(driver, 12)


def free(real: Side, drawn: Side, masks: Masks) -> np.ndarray:
    return _ever(real, drawn, masks)[2]


def background(side: Side, film: Side, driver: np.ndarray) -> np.ndarray:
    """(H, W, 3) linear light of what is behind the bodies, NaN where one is before and after the motion. A drawing
    without still frames has the film's."""
    side = side if side.standing is not None or side.fallen is not None else film
    out = np.full((*side.shape, 3), np.nan, np.float32)
    for picture, row in ((side.fallen, len(side.motion.t) - 1), (side.standing, 0)):
        if picture is not None:
            seen = ~side.grown(covered(side.motion, np.array([row])), 4) & ~side.grown(driver, 4)
            out[seen] = light(picture)[seen]
    return out


# --- which pixel shows what ------------------------------------------------------------------------


def outlines(motion: Motion, row: int) -> list[list[np.ndarray]]:
    """For each body the outline of each of its pieces in the picture, (P, 2) px; an empty list where it is not seen."""
    out = []
    for n, form in enumerate(motion.forms):
        turned = geom.quat_to_mat(motion.quat[row, n])
        seen = [motion.camera.project(p @ turned.T + motion.pos[row, n])[0] for p in form.pieces]
        out.append([cv2.convexHull(p.astype(np.float32))[:, 0] for p in seen if np.isfinite(p).all()])
    return out


def covered(motion: Motion, rows: np.ndarray) -> np.ndarray:
    """(H, W) bool: where a body is in any of these rows."""
    made = np.zeros((motion.camera.size[1], motion.camera.size[0]), np.uint8)
    for row in rows:
        for pieces in outlines(motion, row):
            for outline in pieces:
                cv2.fillConvexPoly(made, np.round(outline).astype(np.int32), 1)
    return made > 0


@lru_cache(maxsize=2)
def _rays(size: tuple[int, int], K: bytes, dist: bytes, pose: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Where the camera stands, and (H, W, 3) the direction in which each pixel looks, in the world."""
    width, height = size
    y, x = np.mgrid[:height, :width].astype(np.float64) + 0.5
    K, dist, pose = (np.frombuffer(b) for b in (K, dist, pose))
    flat = cv2.undistortPoints(np.stack([x, y], -1).reshape(-1, 1, 2), K.reshape(3, 3), dist)[:, 0]
    pose = pose.reshape(4, 4)
    ways = np.column_stack([flat, np.ones(len(flat))]) @ pose[:3, :3].T
    return pose[:3, 3], ways.reshape(height, width, 3)


def rays(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    return _rays(tuple(camera.size), *(np.asarray(x, float).tobytes() for x in (camera.K, camera.dist, camera.T())))


def faces(motion: Motion, row: int) -> tuple[np.ndarray, dict[int, tuple[str, str]]]:
    """(H, W) int: the number of the face that a pixel shows, 0 for none, and whose face each number is."""
    camera = motion.camera
    eye, ways = rays(camera)
    depth, shown = np.full(ways.shape[:2], np.inf), np.zeros(ways.shape[:2], int)
    names: dict[int, tuple[str, str]] = {}
    for n, form in enumerate(motion.forms):
        turned = geom.quat_to_mat(motion.quat[row, n])
        for piece in form.pieces:
            points = piece @ turned.T + motion.pos[row, n]
            if not np.isfinite(points).all():
                continue
            hull = ConvexHull(points)
            left = np.ones(len(hull.simplices), bool)
            while left.any():
                normal = hull.equations[np.flatnonzero(left)[0], :3]
                same = left & (hull.equations[:, :3] @ normal > FLAT)
                left &= ~same
                corners = points[np.unique(hull.simplices[same])]
                if (eye - corners[0]) @ normal <= 0:
                    continue
                outline = cv2.convexHull(camera.project(corners)[0].astype(np.float32))[:, 0]
                if not np.isfinite(outline).all():
                    continue
                inside = np.zeros(shown.shape, np.uint8)
                cv2.fillConvexPoly(inside, np.round(outline).astype(np.int32), 1)
                y, x = np.nonzero(inside)
                far = ((corners.mean(0) - eye) @ normal) / (ways[y, x] @ normal)
                nearer = (far > 0) & (far < depth[y, x])
                number = len(names) + 1
                names[number] = motion.ids[n], _side(normal, camera)
                depth[y[nearer], x[nearer]], shown[y[nearer], x[nearer]] = far[nearer], number
    return shown, names


def _side(normal: np.ndarray, camera: Camera) -> str:
    """What a person would call a face that looks this way."""
    if abs(normal[2]) > 0.7:
        return "top" if normal[2] > 0 else "bottom"
    x, _, z = normal @ camera.T()[:3, :3]
    return "front" if -z >= abs(x) else "right" if x > 0 else "left"


# --- things at rest --------------------------------------------------------------------------------


def colours(side: Side, hidden: np.ndarray) -> list[Face]:
    """The mean colour of every face that is large enough to have one, without its rim. `hidden`: where something
    passes in front."""
    shown, names = side.shown
    rim = max(2, round(3 * side.px))  # colour may be stored at half the resolution
    out = []
    for number, (body, name) in names.items():
        inner = cv2.erode((shown == number).astype(np.uint8), np.ones((2 * rim + 1, 2 * rim + 1), np.uint8)) > 0
        inner &= ~hidden
        if inner.sum() >= max(20, 150 * side.px**2):
            levels = side.standing[inner]
            out.append(Face(body, name, levels.mean(0), light(levels).mean(0)))
    return out


Need = tuple[float, float]  # see soft.needed


def softer(real: Side, drawn: Side, hidden: np.ndarray) -> dict[tuple[str, str], tuple[Need, Need | None]]:
    """The blur that the drawing needs at every long outline between a standing body and the background to look like
    the film: that of brightness and that of colour, which video keeps apart. Below zero where the film needs it."""
    owners, px = [], real.px
    for side in (real, drawn):
        shown, names = side.shown
        owners.append(np.array([""] + [names[k][0] for k in sorted(names)])[shown])
        owners[-1][hidden] = "?"
    film, drawing = (soft.split(side.standing) for side in (real, drawn))
    out: dict[tuple[str, str], tuple[Need, Need | None]] = {}
    size: dict[tuple[str, str], float] = {}
    for n, form in enumerate(real.motion.forms):
        for piece in form.pieces:
            seen = [_seen(side.motion, n, piece) for side in (real, drawn)]
            if not all(np.isfinite(points).all() for points in seen):
                continue
            ring = cv2.convexHull(seen[0].astype(np.float32), returnPoints=False)[:, 0]
            for a, b in zip(ring, np.roll(ring, -1)):
                cut = _beside(seen, a, b, seen[0][ring].mean(0), owners, real.motion.ids[n], px)
                if cut is None:
                    continue
                window, strip, length = cut
                steps = [_step(part[window], strip) for part in (*film, *drawing)]
                key = real.motion.ids[n], _where(strip.normal)
                if min(steps[0], steps[2]) >= STEP[0] and length > size.get(key, 0):
                    blurs = [soft.needed(d[window], f[window], strip) for f, d in zip(film, drawing)]
                    out[key] = blurs[0], blurs[1] if min(steps[1], steps[3]) >= STEP[1] else None
                    size[key] = length
    return out


def _seen(motion: Motion, n: int, piece: np.ndarray) -> np.ndarray:
    """(P, 2) px: the corners of a piece of body n before anything moves."""
    return motion.camera.project(piece @ geom.quat_to_mat(motion.quat[0, n]).T + motion.pos[0, n])[0]


def _step(part: np.ndarray, strip: soft.Strip) -> float:
    """How many levels the inside is apart from the outside."""
    values, far = part[strip.y, strip.x], 0.5 * np.abs(strip.inside).max()
    return float(np.linalg.norm(values[strip.inside > far].mean(0) - values[strip.inside < -far].mean(0)))


def _where(normal: np.ndarray) -> str:
    if abs(normal[0]) >= abs(normal[1]):
        return "left" if normal[0] > 0 else "right"
    return "top" if normal[1] > 0 else "bottom"


def _beside(
    seen: list[np.ndarray], a: int, b: int, middle: np.ndarray, owners: list[np.ndarray], body: str, px: float
) -> tuple[tuple[slice, slice], soft.Strip, float] | None:
    """The pixels beside the outline from corner a to b, half way between where the film and where the drawing have
    it. Only stretches where nothing but this body and the background is near."""
    start, end = (sum(points[k] for points in seen) / 2 for k in (a, b))
    length, reach = float(np.linalg.norm(end - start)), max(8 * px, 5)
    if length < max(40 * px, 12):
        return None
    along = (end - start) / length
    inward = np.array([-along[1], along[0]])
    inward = inward if (middle - start) @ inward > 0 else -inward
    low, high = np.minimum(start, end) - reach, np.maximum(start, end) + reach
    low, high = np.floor(low).astype(int), np.ceil(high).astype(int)
    height, width = owners[0].shape
    if (low < 0).any() or high[0] >= width or high[1] >= height:
        return None
    y, x = np.mgrid[low[1] : high[1], low[0] : high[0]].reshape(2, -1)
    off = np.stack([x, y], -1) + 0.5 - start
    s, d = off @ along / length, off @ inward
    ends = [[(points[k] - middle_of) @ inward for k, middle_of in ((a, start), (b, end))] for points in seen]
    apart = np.subtract(ends[0], ends[1])  # film minus drawing, at both ends
    use = (np.abs(d) < reach) & (s > 0.12) & (s < 0.88)
    x, y, s, d = x[use], y[use], s[use], d[use]
    rim = 2 * px + np.abs(apart).max() / 2
    good = np.all([np.where(d > rim, w[y, x] == body, np.where(d < -rim, w[y, x] == "", True)) for w in owners], 0)
    bins = np.clip((s * 40).astype(int), 0, 39)
    whole = np.bincount(bins, ~good, 40) == 0
    keep = whole[bins]
    if keep.sum() < 100 or whole[5:35].mean() < 0.4:
        return None
    room = 8  # px around, for the blur
    top, left = max(low[1] - room, 0), max(low[0] - room, 0)
    window = np.s_[top : high[1] + room, left : high[0] + room]
    s = s[keep]
    strip = soft.Strip(y[keep] - top, x[keep] - left, s, d[keep], inward, apart[0] + (apart[1] - apart[0]) * s)
    return window, strip, length


# --- what never moves ------------------------------------------------------------------------------


def background_blur(real: Side, drawn: Side, free: np.ndarray) -> float | None:
    """How much steeper the sharpest edges of the background are in the film than in the drawing, as a ratio."""
    steep = []
    for side in (real, drawn):
        grey = light(side.standing) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        steep.append(np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)))
    if free.sum() < 1000:
        return None
    both = steep[0] + steep[1]
    use = free & (both >= np.quantile(both[free], 0.997))
    return float(np.median(steep[0][use] / np.maximum(steep[1][use], 1e-6)))


def table(camera: Camera, assets: Assets) -> np.ndarray:
    """(H, W) bool: pixels that look at the support, z = 0, and not at a background thing before it."""
    eye, ways = rays(camera)
    down = ways[..., 2] < -1e-6
    away = np.divide(-eye[2], ways[..., 2], out=np.full(down.shape, np.inf), where=down)
    for a in assets.items:
        if a.role == "background":
            away[_reaches(mesh.read_obj(assets.visual_path(a.id)).vertices, camera) < 0.999 * away] = np.inf
    return away < 100


def _reaches(points: np.ndarray, camera: Camera) -> np.ndarray:
    """(H, W) how far each pixel's ray goes until it enters the hull of these points, in steps of the ray; inf where
    it misses."""
    eye, ways = rays(camera)
    enter, leave = np.zeros(ways.shape[:2]), np.full(ways.shape[:2], np.inf)
    if (
        np.linalg.matrix_rank(points - points[0], tol=1e-6) < 3
    ):  # a flat one: give it some thickness, away from the camera
        normal = np.linalg.svd(points - points.mean(0))[2][-1]
        points = np.concatenate([points, points + 1e-4 * normal * np.sign(normal @ (points[0] - eye))])
    walls = ConvexHull(points).equations
    for wall in walls[np.unique(np.round(walls, 4), axis=0, return_index=True)[1]]:
        along, from_eye = ways @ wall[:3], eye @ wall[:3] + wall[3]
        crosses = np.divide(-from_eye, along, out=np.full(along.shape, np.inf), where=np.abs(along) > 1e-12)
        enter = np.where(along < 0, np.maximum(enter, crosses), enter)
        leave = np.where(along > 0, np.minimum(leave, crosses), np.where((along == 0) & (from_eye > 0), -np.inf, leave))
    return np.where(enter < leave, enter, np.inf)


def ratio(side: Side, free: np.ndarray, still: np.ndarray) -> np.ndarray:
    """(H, W, 3) how bright the background is with the things standing against how bright with them fallen, without
    noise. `still`: pixels far from the things; a camera that opens up a little during the clip shows there, and is
    taken out."""
    weight = free.astype(np.float32)

    def smooth(picture: np.ndarray) -> np.ndarray:
        sigma = 4 * side.px
        spread = np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1e-3)[..., None]
        return cv2.GaussianBlur(light(picture) * weight[..., None], (0, 0), sigma) / spread

    standing, fallen = smooth(side.standing), smooth(side.fallen)
    changed = standing / np.maximum(fallen, 1e-4)
    return changed / (np.median(changed[still], 0) if still.any() else 1.0)


def below(side: Side) -> np.ndarray:
    """(H, W) bool: the strip of 80 px under the feet of the standing bodies, where the table mirrors them."""
    shown = side.shown[0] > 0
    height = len(shown)
    low = np.where(shown.any(0), height - 1 - shown[::-1].argmax(0), height)
    rows = np.arange(height)[:, None]
    return (rows > low + 4 * side.px) & (rows < low + 84 * side.px)


# --- the driver ------------------------------------------------------------------------------------


def driver_off(real: Side, drawn: Side, masks: Masks, frames: np.ndarray, blocks: np.ndarray) -> np.ndarray | None:
    """Share of the pixels around the driver that are off by more than 10 levels, in five of these frames."""
    around = np.zeros(real.shape, bool)
    for body in masks.ids("driver"):
        around |= masks.mask(body).any(0)
    if not around.any():
        return None
    y, x = np.nonzero(around)
    window = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    use = ~real.grown(blocks, 9)[window]
    five = frames[np.unique(np.linspace(0, len(frames) - 1, 5).astype(int))]
    grey = [side.read(five)[:, *window].astype(np.float32) @ (0.299, 0.587, 0.114) for side in (real, drawn)]
    return ((np.abs(grey[0] - grey[1]) > 10) & use).sum((1, 2)) / max(use.sum(), 1)


# --- things that move fast -------------------------------------------------------------------------


@dataclass(frozen=True)
class Shutter:
    exposure: float | None  # frames for which the shutter is open
    readout: float | None  # frames from the first to the last row of the picture
    error: float | None  # of the readout, one sigma
    edges: int  # outlines measured
    rows: int  # picture rows of them


@dataclass(frozen=True)
class _Edge:
    """An outline that runs down the picture while it moves across it, row by row."""

    y: np.ndarray
    x: np.ndarray  # where the motion has it in the middle of the frame, px
    speed: np.ndarray  # px in a frame
    gain: np.ndarray  # speed gained in a frame
    inward: int  # +1: the body lies to the right
    body: int


def shutter(side: Side, bare: np.ndarray) -> Shutter:
    """How long the camera was open and how long it took to read its rows, from the outlines that move. `bare`: the
    background in linear light, NaN where a body always stands."""
    found = []
    for frame in side.during:
        moving = list(_moving_edges(side, int(frame)))
        if moving:
            picture = light(side.read(np.array([frame]))[0].astype(np.float32))
            shown = faces(side.motion, int(frame))
            found += [(edge, *seen) for edge in moving if (seen := _measure(edge, picture, bare, shown, side))]
    readout, error = _readout([f for f in found if np.abs(f[0].speed).max() >= FAST * side.px], side)
    exposure = _exposure(found, readout or 0.0, side)
    return Shutter(exposure, readout, error, len(found), sum(int(good.sum()) for *_, good in found))


def _readout(found: list, side: Side) -> tuple[float | None, float | None]:
    """Frames from the first to the last row, and its error, from the bend: a row further down shows an outline later,
    so one that turns is bent. A pose that is a little off moves or tilts an outline, but does not bend it."""
    if not found:
        return None, None
    height, bend, off = side.shape[0], [], []
    for edge, x, width, good in found:
        y, w = edge.y[good], 1 / (0.6 * side.px + 0.03 * width[good])
        line = np.stack([np.ones_like(y), (y - y.mean()) / height], -1) * w[:, None]
        for values, out in ((edge.speed[good] * (y / height - 0.5), bend), ((x - edge.x)[good], off)):
            out.append(values * w - line @ np.linalg.lstsq(line, values * w, rcond=None)[0])
    bend, off = np.concatenate(bend), np.concatenate(off)
    _, (readout,), (error,) = _fitted(bend[:, None], off)
    return (readout, error) if error < READOUT_KNOWN else (None, None)


def _exposure(found: list, readout: float, side: Side) -> float | None:
    """Frames for which the shutter is open: smear² = sharp² + (open · speed)², where sharp is how wide the outline of a
    thing at rest looks. Both come from the same rows, because the film's outlines are not as sharp as the drawing's."""
    if not found:
        return None
    speed = np.concatenate([(e.speed + e.gain * readout * (e.y / side.shape[0] - 0.5))[ok] for e, _, _, ok in found])
    smear = np.concatenate([width[ok] for _, _, width, ok in found])
    use = np.abs(speed) > SLOW * side.px
    if use.sum() < 100:
        return None
    speed, smear = speed[use], smear[use]
    wide, out = np.maximum(smear, side.px), None
    for _ in range(
        5
    ):  # a wide smear is known less well than a narrow one, and how wide it is comes from the line itself
        weight = 1 / (2 * wide * (0.6 * side.px + 0.05 * wide))
        _, (sharp, out), (_, error) = _fitted(np.stack([weight, weight * speed**2], 1), weight * smear**2)
        wide = np.sqrt(np.maximum(sharp + out * speed**2, side.px**2))
    return float(np.sqrt(out)) if out > 0 and error / out < 2 * EXPOSURE_KNOWN else None


def _fitted(rows: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What of each value is left, the factors of the least squares that outliers do not move, and their errors. Rows
    of a picture beside each other share theirs: about ten of them make one measurement."""
    trust, factors = np.ones(len(values)), np.zeros(rows.shape[1])
    for _ in range(30):
        inverse = np.linalg.pinv((rows * trust[:, None]).T @ rows)
        factors = inverse @ (rows * trust[:, None]).T @ values
        left = values - rows @ factors
        trust = 1 / (1 + (left / (2 * max(np.median(np.abs(left)) * 1.48, 1e-9))) ** 2)
    spread = 10 * (trust * left**2).sum() / trust.sum()
    return left, factors, np.sqrt(np.diag(inverse) * spread)


def _moving_edges(side: Side, frame: int):
    """The outlines in this frame that move, evenly enough to know how fast, and are longer down than across."""
    motion, px, height = side.motion, side.px, side.shape[0]
    if not 1 < frame < len(motion.t) - 2:
        return
    five = slice(frame - 2, frame + 3)
    for n, form in enumerate(motion.forms):
        turned = geom.quat_to_mat(motion.quat[five, n])
        for piece in form.pieces:
            seen = motion.camera.project(np.einsum("fij,pj->fpi", turned, piece) + motion.pos[five, n, None])[0]
            if not np.isfinite(seen).all():
                continue
            ring = cv2.convexHull(seen[2].astype(np.float32), returnPoints=False)[:, 0]
            middle = seen[2][ring].mean(0)
            for a, b in zip(ring, np.roll(ring, -1)):
                (x0, y0), (x1, y1) = seen[2, a], seen[2, b]
                down = np.abs(seen[:, b, 1] - seen[:, a, 1])
                if down[2] < 40 * px or down.min() < 20 * px or abs(x1 - x0) > abs(y1 - y0):
                    continue
                low, high = sorted((y0, y1))
                y = np.arange(max(np.ceil(low + 0.05 * (high - low)), 1), min(high - 0.05 * (high - low), height - 1))
                y = y[:: max(1, round(2 * px))] + 0.5
                x = np.stack([p[a, 0] + (y - p[a, 1]) * (p[b, 0] - p[a, 0]) / (p[b, 1] - p[a, 1]) for p in seen])
                speed, rough = SPEED @ x, (x[3] - x[1]) / 2
                even = np.abs(speed - rough) < 0.2 * np.abs(speed) + px
                if len(y) >= 12 and even.all() and np.abs(speed).max() >= SLOW * px:
                    inward = 1 if middle[0] > np.interp(middle[1], y, x[2]) else -1
                    yield _Edge(y, x[2], speed, GAIN @ x, inward, n)


def _measure(
    edge: _Edge, picture: np.ndarray, bare: np.ndarray, shown: tuple[np.ndarray, dict], side: Side
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Where each row of the picture has this outline, how wide it is smeared there, and which rows can be believed.

    A smeared pixel is a mixture of the background and the body. Its share of the body, summed over the row, says
    where the middle of the smear is, and the way from 15 to 85 % how wide it is."""
    px, width = side.px, side.shape[1]
    ids, names = shown
    own = np.array([-1] + [side.motion.ids.index(names[k][0]) for k in sorted(names)])[ids]
    reach = int(np.abs(edge.speed).max() * 0.8 + 24 * px)
    rows = np.floor(edge.y).astype(int)
    steps = np.arange(-reach, reach + 1)[:: edge.inward]  # from outside to inside
    columns = np.round(edge.x).astype(int)[:, None] + steps
    there = (columns >= 0) & (columns < width)
    columns = np.clip(columns, 0, width - 1)
    seen, behind, whose, face = (m[rows[:, None], columns] for m in (picture, bare, own, ids))
    known = there & np.isfinite(behind).all(-1)
    behind = np.nan_to_num(behind)
    middle, wide = edge.x.copy(), np.maximum(np.abs(edge.speed) * 0.5, 3 * px)
    good = np.ones(len(rows), bool)
    for _ in range(5):
        q = edge.inward * (columns + 0.5 - middle[:, None])
        half = wide[:, None] / 2 + 3 * px
        outside = there & (q < -half) & (q > -half - 16 * px) & (whose == -1)
        inside = there & (q > half) & (q < half + 10 * px) & (whose == edge.body)
        good = (outside.sum(1) >= max(3, 6 * px)) & (inside.sum(1) >= max(2, 5 * px))
        ramp = (np.abs(q) <= half) & there
        good &= (ramp.sum(1) >= 3) & _one_face(face, inside)
        if good.sum() < 10:
            return None
        gain = _over(outside, seen * behind) / np.maximum(_over(outside, behind * behind), 1e-9)
        beside, body = (_over(w, seen) / np.maximum(w.sum(1), 1)[:, None] for w in (outside, inside))
        bare_seen = (known | ~(ramp | outside)).all(1)[:, None, None]
        back = np.where(bare_seen, behind * gain[:, None], beside[:, None])
        step = body[:, None] - back
        size = (step**2).sum(-1)
        share = ((seen - back) * step).sum(-1) / np.maximum(size, 1e-9)
        good &= np.where(ramp, size, np.inf).min(1) > 0.02**2
        first = np.where(ramp, q, np.inf).min(1) - 0.5
        x = middle + edge.inward * (first + np.where(ramp, 1 - share, 0).sum(1))
        smear = _smear(share, ramp)
        good &= np.isfinite(smear)
        fits = _curve(edge.y, x, good, 2), _curve(edge.y, smear, good, 1)
        if fits[0] is None or fits[1] is None:
            return None
        middle, wide = fits[0][0], np.clip(fits[1][0], 2.5 * px, 1.2 * np.abs(edge.speed) + 6 * px) * 1.2
        good = fits[0][1] & fits[1][1]
    enough = good.sum() >= 12 and np.std((x - middle)[good]) < 1.2 * px + 0.03 * np.median(smear[good])
    return (x, smear, good) if enough else None


def _over(use: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.where(use[..., None], values, 0).sum(1)


def _one_face(face: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """(Y,) whether the pixels inside show one face: two would make two colours."""
    high, low = np.where(inside, face, 0).max(1), np.where(inside, face, 10**6).min(1)
    return high == low


def _smear(share: np.ndarray, ramp: np.ndarray) -> np.ndarray:
    """(Y,) px from 15 to 85 % of the step, divided by the 70 % between them. The rows run from outside to inside."""
    share = np.where(ramp, share, np.where(np.cumsum(ramp, 1) > 0, 1.0, 0.0))
    padded = np.pad(share, ((0, 0), (1, 1)), mode="edge")
    even = (padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3
    line, columns = np.arange(len(even)), np.arange(even.shape[1])
    up = (even > 0.85).argmax(1)
    under = np.where((even < 0.15) & (columns < up[:, None]), columns, -1).max(1)
    fine = (up > 0) & (under >= 0)
    after, before = np.clip(up, 1, None), np.clip(under, 0, even.shape[1] - 2)
    a, b = even[line, after - 1], even[line, after]
    c, d = even[line, before], even[line, before + 1]
    end = after - 1 + (0.85 - a) / np.where(np.abs(b - a) > 1e-9, b - a, 1)
    start = before + (0.15 - c) / np.where(np.abs(d - c) > 1e-9, d - c, 1)
    return np.where(fine, (end - start) / 0.7, np.nan)


def _curve(y: np.ndarray, values: np.ndarray, good: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray] | None:
    """A smooth curve through the rows that lie on one, at all rows, and which do."""
    use = good & np.isfinite(values)
    scale = (y - y.mean()) / max(np.ptp(y), 1)
    for _ in range(4):
        if use.sum() < 10:
            return None
        curve = np.polyval(np.polyfit(scale[use], values[use], degree), scale)
        off = np.abs(values - curve)
        use = good & np.isfinite(values) & (off < 3.5 * (1.48 * np.median(off[use]) + 0.15))
    return curve, use
