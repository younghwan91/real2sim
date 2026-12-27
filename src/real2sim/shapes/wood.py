"""A piece of wood from its edges: centre line, width and height at nodes along it, free to bend, crack and taper."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from ..contract import Refused, mesh
from .film import Film, sample
from .patch import Patch
from .turn import Turn

THIN = 2.5e-4  # m, the least width and height
REACH = 15.0  # px of the camera's grid to either side of the expected centre line
STRAIGHT = 0.03  # m next to the tape that tell how the wood goes on below it
BEYOND = 0.012  # m past the end of the asset's wood in which its real end is looked for
LEAST = 9.0  # px of the film: thinner wood has no measurable edges
TOUCH = 5e-5  # m between the disc and the lowest place of wood that lies on it
FINE = 6  # samples to a px of the camera's grid on the lines across the wood
SHADE = (
    0.5,
    0.25,
)  # what is left of the difference between wood and background at its edge: in the light, and in shade


@dataclass
class Rod:
    """Metres in the turning frame; `x` runs along the wood, all other numbers belong to the places `x`."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    width: np.ndarray
    height: np.ndarray
    rounding: float = 0.0  # of the long edges

    def at(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Centre (y, z), width and height; below the tape it goes on as straight as it comes out."""
        near = self.x <= self.x[0] + STRAIGHT
        out = []
        for values in (self.y, self.z, self.width, self.height):
            slope, start = np.polyfit(self.x[near], values[near], 1) if near.sum() > 1 else (0.0, values[0])
            if values is self.width or values is self.height:
                slope, start = 0.0, float(np.median(values[near]))
            out.append(np.where(x < self.x[0], start + slope * x, np.interp(x, self.x, values)))
        return tuple(out)

    def top(self, x: np.ndarray) -> np.ndarray:
        _, z, _, height = self.at(x)
        return z + height / 2

    def corners(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 4, 3) centres of the four round edges, and (N,) their radius."""
        y, z, width, height = self.at(x)
        width, height = np.maximum(width, THIN), np.maximum(height, THIN)
        r = np.minimum(self.rounding, 0.45 * np.minimum(width, height))
        sides = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
        return np.stack([np.stack([x, y + a * (width / 2 - r), z + b * (height / 2 - r)], -1) for a, b in sides], 1), r

    def patch(self, start: float, end: float, name: str, step: float = 1e-3, around: int = 6) -> Patch:
        """The skin between two places. Its seam runs along the bottom."""
        x = np.unique(np.r_[np.arange(start, end, step), end, self.x[(self.x > start) & (self.x < end)]])
        centre, r = self.corners(x)
        quarter = np.linspace(0, -np.pi / 2, around)
        arcs = [
            [centre[:, corner] + r[:, None] * np.array([0, np.cos(a), np.sin(a)]) for a in first + quarter]
            for corner, first in ((2, -np.pi / 2), (3, np.pi), (0, np.pi / 2), (1, 0.0))
        ]
        sides = [
            [a[-1] + (b[0] - a[-1]) * f for f in (0.25, 0.5, 0.75)] for a, b in pairwise([arcs[3], *arcs])
        ]  # the flat ones: below, left, top, right
        ring = [*sides[0][1:], *arcs[0], *sides[1], *arcs[1], *sides[2], *arcs[2], *sides[3], *arcs[3], *sides[0][:2]]
        return Patch(np.stack(ring), "wood", name=name)


def cap(rod: Patch, column: int, name: str, rings: int = 4) -> Patch:
    """The cut end of a rod's skin."""
    rim = rod.points[:, column]
    middle = rim.mean(0)
    points = middle + (rim - middle) * np.linspace(0.02, 1, rings)[:, None, None]
    return Patch(points if column else points[::-1], rod.group, name=name)


def from_mesh(body: mesh.Mesh, start: float, step: float, rounding: float | None = None) -> Rod:
    """A rod like `body` (turning frame), from its sections at places from `start` to its outer end. `rounding` (m) of its long edges;
    None: as much as the section lacks to a rectangle."""
    corners = body.vertices[body.faces]
    low, end = body.vertices[:, 0].min(), body.vertices[:, 0].max()
    x = np.linspace(start, end, max(3, int((end - start) / step) + 1))
    found, cut_off = [], []
    for place in np.clip(x, low + 1e-4, end - 1e-4):
        side = corners[..., 0] > place
        cut = corners[side.any(1) & ~side.all(1)]
        points = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = cut[:, a], cut[:, b]
            over = (p[:, 0] > place) != (q[:, 0] > place)
            share = (place - p[over, 0]) / (q[over, 0] - p[over, 0])
            points.append(p[over] + share[:, None] * (q[over] - p[over]))
        points = np.concatenate(points)
        if not len(points):
            raise Refused("no_rod", f"the thing has no section at {place * 1e3:.0f} mm")
        first, last = points.min(0)[1:], points.max(0)[1:]
        found.append([*(first + last) / 2, *(last - first)])
        cut_off.append(np.prod(last - first) - ConvexHull(points[:, 1:]).volume)
    if rounding is None:
        rounding = float(np.sqrt(max(np.median(cut_off), 0) / (4 - np.pi)))
    return Rod(x, *np.array(found).T, rounding=rounding)


def stretched(rod: Rod, end: float, count: int) -> Rod:
    """The same wood with `count` nodes up to `end`."""
    x = np.linspace(rod.x[0], end, count)
    last = len(rod.x) - 3
    out = {}
    for k in ("y", "z", "width", "height"):
        values = getattr(rod, k)
        slope = (values[-1] - values[last]) / (rod.x[-1] - rod.x[last])
        out[k] = np.where(x > rod.x[-1], values[-1] + slope * (x - rod.x[-1]), np.interp(x, rod.x, values))
    return replace(rod, x=x, **out)


def ending(film: Film, turn: Turn, rod: Rod, windows: np.ndarray) -> tuple[float, float, int]:
    """Where the wood ends (m along it), how far the frames disagree about that (m) and how many tell. There its colour has given way,
    half and half, to what lies behind. When hardly a frame tells, it is the end that `rod` has."""
    x = np.arange(rod.x[0] + 0.5 * np.ptp(rod.x), rod.x[-1] + BEYOND, 1e-4)
    longer = stretched(rod, x[-1], 40)
    line, bright, found = np.stack([x, *longer.at(x)[:2]], -1), len(x) // 3, []
    for i, t in enumerate(film.t):
        middle = film.pixels(turn.world(line, t))[0]
        ahead = (middle[-1] - middle[0]) / np.linalg.norm(middle[-1] - middle[0])
        across = np.array([-ahead[1], ahead[0]]) * film.scale
        pixel = middle + across * np.linspace(-1.5, 1.5, 7)[:, None, None]  # the line may pass beside a thin end
        same = np.flatnonzero(windows == windows[i])
        behind = np.median([sample(film.images[j], pixel) for j in same[:: max(1, len(same) // 13)]], 0)
        seen = sample(film.images[i], pixel)
        if film.others[i].any():
            seen[np.nan_to_num(sample(film.others[i].astype(np.float32), pixel / film.scale), nan=1) > 0] = np.nan
        if not np.isfinite(seen[:, :bright]).any():
            continue
        way = np.nanmedian(seen[:, :bright], (0, 1)) - behind
        clear = (way * way).sum(-1)
        share = np.where(clear > 900, ((seen - behind) * way).sum(-1) / np.maximum(clear, 900), np.nan)
        wood = share.max(0) > 0.5  # NaN is no wood
        last = np.flatnonzero(wood)
        if (
            len(last)
            and wood[: last[-1]].mean() > 0.9
            and np.isfinite(share[:, last[-1] :][:, :20]).all()
            and last[-1] + 20 < len(x)
        ):
            _, shown = _span(longer, film, turn, x, np.full(len(x), t), np.tile(ahead, (len(x), 1)))
            found.append(np.interp(middle[last[-1]] @ ahead, shown, x))  # a cut face shows beyond its middle
    if len(found) < 5:
        return float(rod.x[-1]), float("nan"), len(found)
    end = float(np.median(found))
    return end, float(1.48 * np.median(np.abs(found - np.array(end)))), len(found)


@dataclass
class Edges:
    frame: np.ndarray  # (N,) row in the film
    x: np.ndarray  # (N,) m, place along the wood
    low: np.ndarray  # (N, 2) px of the film, where the wood ends on either side
    high: np.ndarray
    across: np.ndarray  # (N, 2) unit vector in the picture from low to high

    def part(self, keep: np.ndarray) -> Edges:
        return Edges(*(getattr(self, k)[keep] for k in self.__dataclass_fields__))


def edges(film: Film, turn: Turn, rod: Rod, places: np.ndarray, windows: np.ndarray) -> Edges:
    """Both edges of the wood in every frame of the film. `windows` (F,): frames with the same number share a background."""
    middle = np.stack([places, *rod.at(places)[:2]], -1)
    offset = np.arange(-REACH * FINE, REACH * FINE + 1) * film.scale / FINE
    lines = []
    for t in film.t:
        here, ahead = (film.pixels(turn.world(middle + [d, 0, 0], t))[0] for d in (0.0, 1e-3))
        along = (ahead - here) / np.linalg.norm(ahead - here, axis=1, keepdims=True)
        lines.append((here, np.stack([-along[:, 1], along[:, 0]], -1)))
    colour = np.nanmedian([sample(p, here) for p, (here, _) in zip(film.images, lines)], axis=(0, 1))
    size = sum(rod.at(places)[2:])
    out = []
    for i, (here, across) in enumerate(lines):
        same = np.flatnonzero(windows == windows[i])
        swept = np.abs(turn.rate * np.ptp(film.t[same]) * places) > 3 * size  # else the wood hides the background
        same = same[:: max(1, len(same) // 13)]
        pixel = here[:, None] + across[:, None] * offset[:, None]
        seen = sample(film.images[i], pixel)
        behind = np.median([sample(film.images[j], pixel) for j in same], 0)
        if film.others[i].any():
            seen[np.nan_to_num(sample(film.others[i].astype(np.float32), pixel / film.scale), nan=1) > 0] = np.nan
        low, high = _span(rod, film, turn, places, np.full(len(places), film.t[i]), across)
        for k in np.flatnonzero(swept):
            found = _bar(seen[k], behind[k], colour, (high[k] - low[k]) * FINE / film.scale)
            if found:
                ends = (here[k] + across[k] * np.interp(f, range(len(offset)), offset) for f in found)
                out.append((i, places[k], *next(ends), *next(ends), *across[k]))
    table = np.array(out).reshape(-1, 8)
    return Edges(table[:, 0].astype(int), table[:, 1], table[:, 2:4], table[:, 4:6], table[:, 6:])


def _bar(seen: np.ndarray, behind: np.ndarray, colour: np.ndarray, width: float) -> tuple[float, float] | None:
    """Both ends (sample numbers) of the bar of wood in a line of colours (S, 3) across it, each half way between the colour
    next to it inside and the one outside: the shadow that the wood throws lies right beside it. One side of the wood may lie in shade,
    and below it may lie its mirror image: the bar closest to the expected `width` tells them apart."""
    if not np.isfinite(seen).all() or not np.isfinite(behind).all():
        return None
    way = colour - behind
    share = ((seen - behind) * way).sum(-1) / np.maximum((way * way).sum(-1), 300)
    if share.max() < 0.35:
        return None
    most = np.median(share[share > 0.5 * share.max()])
    found = []
    for least in SHADE:
        on = np.flatnonzero(share > least * most)
        run = max(np.split(on, np.flatnonzero(np.diff(on) > 1) + 1), key=len)
        ends = _step(seen, float(run[0]), 1), _step(seen, float(run[-1]), -1)
        if None not in ends and ends[1] - ends[0] > FINE:
            found.append(ends)
    if found and found[0][1] - found[0][0] > 0.75 * width:
        return found[0]
    return min(found, key=lambda e: abs(e[1] - e[0] - width), default=None)


def _step(seen: np.ndarray, edge: float, inwards: int) -> float | None:
    """Where the colours (S, 3) along a line are half way from those outside of `edge` to those inside. What counts as inside and
    outside moves with the edge until it stays."""
    near, far = FINE, 5 * FINE // 2 + 1  # samples: beyond the blur of the edge
    for _ in range(4):
        middle = round(edge)
        if not far <= middle < len(seen) - far:
            return None
        a = np.median(seen[np.sort(middle + inwards * np.arange(near, far))], 0)
        b = np.median(seen[np.sort(middle - inwards * np.arange(near, far))], 0)
        if (a - b) @ (a - b) < 300:
            return None
        steps = middle + inwards * np.arange(-far, far)
        inside = (seen[steps] - b) @ (a - b) / ((a - b) @ (a - b))
        over = np.flatnonzero((inside[:-1] < 0.5) & (inside[1:] >= 0.5))
        if not len(over):
            return None
        first = over[np.argmin(np.abs(over - far))]
        before, edge = edge, steps[first] + inwards * (0.5 - inside[first]) / (inside[first + 1] - inside[first])
        if abs(edge - before) < 0.3:
            break
    return float(edge)


def _span(
    rod: Rod, film: Film, turn: Turn, x: np.ndarray, t: np.ndarray, across: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Both ends (N,) of the drawn wood along the lines `across` (N, 2), px of the film from its corner."""
    centre, r = rod.corners(x)
    pixel, depth = film.pixels(turn.world(centre, t[:, None]))
    place = np.einsum("nkj,nj->nk", pixel, across)
    radius = r[:, None] * film.camera.K[0, 0] * film.scale / depth
    return (place - radius).min(1), (place + radius).max(1)


def misses(rod: Rod, film: Film, turn: Turn, seen: Edges) -> np.ndarray:
    """(N, 2) px of the camera's grid: how far the drawn wood ends beyond the seen edges on the low and the high side."""
    low, high = _span(rod, film, turn, seen.x, film.t[seen.frame], seen.across)
    return np.stack([low - (seen.low * seen.across).sum(1), high - (seen.high * seen.across).sum(1)], 1) / film.scale


def width_px(film: Film, turn: Turn, rod: Rod) -> float:
    """px of the film: how wide the wood is drawn, at the median over places and frames."""
    x, out = np.linspace(rod.x[0], rod.x[-1], 9), []
    for t in film.t:
        line = film.pixels(turn.world(np.stack([x, *rod.at(x)[:2]], -1), t))[0]
        way = (line[-1] - line[0]) / np.linalg.norm(line[-1] - line[0])
        low, high = _span(rod, film, turn, x, np.full(9, t), np.tile([-way[1], way[0]], (9, 1)))
        out.append(high - low)
    return float(np.median(out))


def _soft(values: np.ndarray, scale: float) -> np.ndarray:
    """Residuals whose squares sum up to a soft L1 loss."""
    return np.sign(values) * scale * np.sqrt(2 * (np.sqrt(1 + (values / scale) ** 2) - 1))


def fit(
    film: Film, turn: Turn, rod: Rod, windows: np.ndarray, disc: np.ndarray | None = None, reach: float = 0.0,
    rests: float = 0.0,
) -> tuple[Turn, Rod, dict]:  # fmt: skip
    """The rod whose silhouette runs along the edges in all frames. Bends cost little where they are sharp and few.

    `disc` (F, 2): px of the film by which the pattern on the disc, out to `reach`, lies beside `turn` in each frame. With
    it axis and rate are fitted once more: the wood reaches three times as far out as the pattern. `rests`: the wood lies on
    a disc of this radius (m), so where it comes out of the tape the two touch. The height that the edges alone give is noted: half a
    millimetre or more speaks against the camera, not against the contact.
    """
    if (wide := width_px(film, turn, rod)) < LEAST:
        raise Refused("too_small", f"the wood is {wide:.1f} px wide in the film, its edges need {LEAST:.0f}")
    n, middle, numbers = len(rod.x), float(film.t.mean()), {}
    ring = np.arange(12) * np.pi / 6
    points = np.stack([np.cos(ring), np.sin(ring), 0 * ring], -1) * np.where(ring % 1 < 0.5, 0.5, 1.0)[:, None] * reach
    known = 0 if disc is None else 3 + 24  # the turn (its angle only names the x axis), and the points of the pattern

    def under(rod: Rod, first: float) -> float:
        """mm between the disc and the underside of the wood, taken as straight from the place `first` on, where it is lowest."""
        x = np.linspace(first, max(min(rests, first + STRAIGHT), first + 2e-3), 20)
        _, z, _, height = rod.at(x)
        return float(np.polyval(np.polyfit(x, z - height / 2, 1), x[[0, -1]]).min() * 1e3)

    def made(p: np.ndarray) -> tuple[Turn, Rod]:
        y, z, width, height = p[known:].reshape(4, n) * 1e-3
        now = turn
        if known:
            right, back, rate = p[:3] * [1e-3, 1e-3, 1e-2]
            now = replace(
                turn, x=turn.x + right, y=turn.y + back, angle=turn.angle - rate * middle, rate=turn.rate + rate
            )
        return now, replace(rod, y=y, z=z, width=width, height=height)

    if known:
        tracks = film.pixels(turn.world(points, film.t[:, None]))[0] + disc[:, None]

    def residual(p: np.ndarray, seen: Edges) -> np.ndarray:
        now, wood = made(p)
        bend = np.diff(np.diff(p[known:].reshape(4, n), axis=1) / (np.diff(rod.x) * 1e3), axis=1)
        out = [_soft(misses(wood, film, now, seen), 0.5), _soft(8 * bend[:2], 0.1), _soft(4 * bend[2:], 0.2)]
        if known:
            moved = points + np.c_[p[3:known].reshape(12, 2) * 1e-3, np.zeros(12)]
            off = film.pixels(now.world(moved, film.t[:, None]))[0] - tracks
            out += [1.5 * _soft(off / film.scale, 0.5), 1e-3 * p[:known]]
        return np.concatenate([o.ravel() for o in out])

    p = np.r_[np.zeros(known), np.concatenate([rod.y, rod.z, rod.width, rod.height]) * 1e3]
    for again in range(3):
        now, wood = made(p)
        if again:  # only now it is known where to look for its end
            end, spread, told = ending(film, now, wood, windows)
            numbers |= {"end_mm": [round(end * 1e3, 2), round(spread * 1e3, 2)], "end_frames": told}
            rod = stretched(wood, end, n)
            p[known:] = np.concatenate([rod.y, rod.z, rod.width, rod.height]) * 1e3
            now, wood = made(p)
        places = np.arange(rod.x[0] + 2e-3, rod.x[-1] - 1e-3, 2.5e-3)
        seen = edges(film, now, wood, places, windows)
        if len(np.unique(seen.frame)) < 8 or len(seen.x) < 4 * n:
            raise Refused("wood_not_seen", f"only {len(seen.x)} pairs of edges in {len(np.unique(seen.frame))} frames")
        p = least_squares(residual, p, args=(seen,), max_nfev=8).x
        now, wood = made(p)
        seen = seen.part(np.abs(misses(wood, film, now, seen)).max(1) < 2.5)
        p = least_squares(residual, p, args=(seen,), max_nfev=8).x
    if rests:  # lower the wood as a whole, then let everything but its height give way
        above = under(made(p)[1], seen.x.min())
        numbers["above_disc_mm"] = round(above, 2)
        p[known + n : known + 2 * n] -= above - TOUCH * 1e3
        free = np.r_[np.arange(known + n), np.arange(known + 2 * n, known + 3 * n)]

        def rest(q: np.ndarray) -> np.ndarray:
            return residual(
                np.r_[q[: known + n], p[known + n : known + 2 * n], q[known + n :], p[known + 3 * n :]], seen
            )

        p[free] = least_squares(rest, p[free], max_nfev=12).x
    now, wood = made(p)
    off = misses(wood, film, now, seen)
    numbers |= {"edge_pairs": len(seen.x), "edge_frames": len(np.unique(seen.frame)),
                "edge_rms_px": round(float(np.sqrt((off**2).mean())), 2)}  # fmt: skip
    if known:
        apart = film.pixels(now.world(points + np.c_[p[3:known].reshape(12, 2) * 1e-3, np.zeros(12)], film.t[:, None]))
        numbers["disc_rms_px"] = round(float(np.sqrt(((apart[0] - tracks) ** 2).mean()) / film.scale), 2)
    return now, wood, numbers


def heading(rod: Rod) -> float:
    """rad, how far the wood next to the tape points away from the x axis."""
    near = rod.x <= rod.x[0] + STRAIGHT
    return float(np.arctan(np.polyfit(rod.x[near], rod.y[near], 1)[0]))


def turned(rod: Rod, angle: float) -> Rod:
    """The same wood in a frame whose x axis points `angle` further to the left."""
    c, s = np.cos(angle), np.sin(angle)
    return replace(rod, x=c * rod.x + s * rod.y, y=c * rod.y - s * rod.x)


def beside(film: Film, turn: Turn, rod: Rod, windows: np.ndarray, disc: np.ndarray | None) -> np.ndarray:
    """(F, 2) px of the film by which the wood lies beside its place in each frame: across it from its edges, along it as the disc
    below, `disc` (F, 2)."""
    shift = np.zeros((len(film.t), 2)) if disc is None else disc.copy()
    seen = edges(film, turn, rod, np.arange(rod.x[0] + 2e-3, rod.x[-1] - 1e-3, 2.5e-3), windows)
    off = -misses(rod, film, turn, seen).mean(1) * film.scale
    for i in np.unique(seen.frame):
        mine = seen.frame == i
        way = seen.across[mine].mean(0)
        way /= np.linalg.norm(way)
        shift[i] += way * (np.clip(np.median(off[mine]), -9, 9) - shift[i] @ way)
    return shift
