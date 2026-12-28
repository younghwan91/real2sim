"""What stands still between a camera and the car that passes it: frames, dirt and mirror images on the glass, ropes, and haze.

A camera in a pit looks up through a glass floor. Every pixel shows light = through * (what lies behind) + own. What lies behind is known from the
picture of the car that `passing` makes, and differs from picture to picture while `through` and `own` stay. A rope that runs the car's way covers
the same places of the car all the time and is in that picture as well, so somebody has to say where the ropes are; what lies behind them is
then taken from both sides.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ...contract import CameraProfile
from .passing import Passing, lamplight

# In logarithms: a place `sure` so far from what lies behind it is dirty, and so are those around it that are `likely` so far. First only the
# worst, because what hides a place of the car for half of the time is in the first picture of it, and makes clean glass beside it look bright
DIRTY = (0.6, 0.4), (0.4, 0.25), (0.2, 0.12), (0.2, 0.12)
FAINT = 0.05  # and so far where a seam goes on between two dirty pieces of it
SEAM = 201, 0.25  # px, the longest such way; and the share of the height that is dirty in a column where a seam runs
RUST = 1.7  # times its weakest colour: own light has no more of another one, because behind a full sensor there is no telling
LEAST = 0.02  # scene light that is added before a logarithm is taken
OFTEN = 2 / 3  # of the pictures up to the touch: in so many the car has to be behind a place
STILL = 0.2  # of the usual change over time: what changes less has nothing behind it that shows
RIM = 24, 3  # px from the upper and lower edge of the picture, and from the others, in which its frame may show
ROPE = 6  # px to both sides of a rope's middle line that may belong to it
BESIDE = 9, 13  # px from there on, up to which its surroundings are
ASTRAY = 8  # px by which somebody may say wrongly where a rope is
FULL = 0.97, 0.05  # a channel behind this share of its limit may have been cut: such a picture counts so little
EVERY = 8  # pictures: from one to the next of those in which the darkest is looked for


def layer(
    film: np.ndarray, passing: Passing, camera: CameraProfile, ropes: Sequence[Sequence[Sequence[float]]] = (),
    letters: Sequence[Sequence[int]] = (), apart: Sequence[Sequence[int]] = (),
) -> np.ndarray:  # fmt: skip
    """(H, W, 4) as `Appearance.front`: light times cover, and cover. `film` (F, H, W, 3) levels; `ropes`: of each some places [x, y] in the
    picture. Boxes [x0, y0, x1, y1]: `letters` with lines that a player burnt in, `apart` with something that stands still for a while only."""
    other, near_a_rope = inside([*letters, *apart], film.shape[1:3]), np.zeros(film.shape[1:3], bool)
    for places in ropes:
        near_a_rope |= _away(np.array(places, float), other.shape) <= ROPE
    least = darkest(film, camera)
    through, own, dirty = _dirt(passing, camera, least, other | near_a_rope)
    for places in ropes:
        _add_rope(through, own, passing, np.array(places, float), dirty | other)
    shut = _shut([film[f] for f in passing.gone]) & _shut(film[::EVERY])
    through[shut], own[shut] = 0, np.mean([passing.light[f] for f in passing.gone], 0)[shut]
    veil = haze(least, dirty | near_a_rope | shut | other)
    full = np.asarray(camera.limit or [1.0] * 3, np.float32)
    clear = through * (1 - (veil / full).max(-1))  # so what is full stays full
    front = np.concatenate([own + veil * through[..., None], 1 - clear[..., None]], -1).astype(np.float32)
    _bridge(front, inside(letters, shut.shape))  # and behind the letters
    return front


def darkest(film: np.ndarray, camera: CameraProfile) -> np.ndarray:
    """(H, W, 3) the least light that each pixel ever shows."""
    light = lambda f: np.maximum(camera.to_linear(film[f] / 255), 0).astype(np.float32)
    return np.min([cv2.GaussianBlur(light(f), (0, 0), 1.0) for f in range(0, len(film), EVERY)], 0)


def inside(boxes: Sequence[Sequence[int]], shape: tuple[int, int]) -> np.ndarray:
    """(H, W) the pixels of these boxes [x0, y0, x1, y1]."""
    mask = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def _dirt(
    passing: Passing, camera: CameraProfile, least: np.ndarray, other: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, W) what the glass lets through, (H, W, 3) its own light, and (H, W) where it is not clean."""
    around, lamps = np.zeros_like(other), lamplight(passing, camera)
    light = {f: passing.light[f] for f in passing.gone}
    even = {f: seen / np.exp(lamps)[..., None] for f, seen in light.items()}
    often = OFTEN * sum(way <= 0 for way in passing.gone.values())
    first = passing.picture(even)
    for sure, likely in DIRTY:
        clean = passing.picture(even, ~around) if around.any() else first
        car = np.where(np.isfinite(clean), clean, first)
        behind = {f: passing.behind(car, f) for f in light}
        ratios = np.stack([np.log((even[f].mean(-1) + LEAST) / (behind[f].mean(-1) + LEAST)) for f in light])
        off = _middle(np.abs(ratios))
        off[(np.isfinite(ratios).sum(0) < often) | other] = 0
        around = (cv2.dilate(_connected(off > likely, off > sure).astype(np.uint8), np.ones((5, 5))) > 0) & ~other
    fit, limit = Lines((*other.shape, 3)), FULL[0] * np.asarray(camera.limit or [np.inf] * 3, np.float32)
    for f, seen in light.items():
        lit = behind[f] * np.exp(lamps)[..., None]
        fit.add(lit, seen, np.where((lit > limit).any(-1), FULL[1], 1.0))
    through, own = fit.solved(least)
    own = np.minimum(own, RUST * own.min(-1, keepdims=True))
    runs = cv2.blur(around.mean(0, dtype=np.float32)[None], (9, 1))[0] > SEAM[1]
    seam = cv2.morphologyEx((around & runs).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((SEAM[0], 3), np.uint8)) > 0
    much = np.where(around, off / likely, np.where(seam & ~other, off / FAINT, 0))
    much = np.clip(2 * much - 1, 0, 1).astype(np.float32)
    return 1 - much * (1 - through), much[..., None] * own, around | (much > 0)


def _middle(values: np.ndarray) -> np.ndarray:
    """(H, W) the median of the finite ones over the pictures (F, H, W), 0 without any."""
    out = np.empty(values.shape[1:], np.float32)
    for top in range(0, len(out), 64):
        rows = np.sort(values[:, top : top + 64], 0)  # NaN goes to the end
        many = np.isfinite(rows).sum(0)
        at = np.maximum(many - 1, 0) // 2
        out[top : top + 64] = np.where(many > 0, np.take_along_axis(rows, at[None], 0)[0], 0)
    return out


def _connected(likely: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """(H, W) the connected parts of `likely` in which some place is `sure`."""
    many, label = cv2.connectedComponents(likely.astype(np.uint8), connectivity=8)
    kept = np.bincount(label[sure & likely], minlength=many) >= 3
    kept[0] = False
    return kept[label]


def _away(places: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """(H, W) px, how far above or below a rope each pixel is; far away beyond its ends."""
    y, x = np.indices(shape, np.float32)
    middle = np.interp(x[0], places[:, 0], places[:, 1])
    return np.where((x >= places[0, 0]) & (x <= places[-1, 0]), np.abs(y - middle), np.inf)


def _add_rope(through: np.ndarray, own: np.ndarray, passing: Passing, places: np.ndarray, taken: np.ndarray) -> None:
    """Puts a rope into the layer. Its cross-section is one for its whole length: a pipe that runs beside it for a while then hardly counts."""
    height, width = through.shape
    pictures = [passing.light[f] for f in passing.gone]
    x = np.arange(width, dtype=np.float32)
    first = np.interp(x, places[:, 0], places[:, 1])
    reach = BESIDE[1] + ASTRAY
    band = lambda picture, middle, far: cv2.remap(
        picture, np.tile(x, (2 * far + 1, 1)), (middle + np.arange(-far, far + 1)[:, None]).astype(np.float32),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # fmt: skip
    # Where it really runs: the darkest line near the one that was told, as a curve that bends evenly
    dark = np.mean([band(np.log(seen[..., 1] + LEAST), first, reach) for seen in pictures], 0)
    dark = cv2.GaussianBlur(dark, (0, 0), sigmaX=40, sigmaY=1) - cv2.GaussianBlur(dark, (0, 0), sigmaX=40, sigmaY=6)
    near = dark[reach - ASTRAY : reach + ASTRAY + 1]
    off, sharp = near.argmin(0) - ASTRAY, np.maximum(-near.min(0), 0)
    inside = (x >= places[0, 0]) & (x <= places[-1, 0]) & (sharp > 0)
    middle = first + np.polyval(np.polyfit(x[inside] / width, off[inside], 2, w=sharp[inside]), x / width)
    free = band((~taken).astype(np.uint8), middle, BESIDE[1]).min(0) > 0
    away = np.arange(-BESIDE[1], BESIDE[1] + 1)
    fit, share = Lines((2 * ROPE + 1, 1, 3)), (np.arange(-ROPE, ROPE + 1) / (2 * BESIDE[0]) + 0.5)[:, None, None]
    for picture in pictures:
        seen = band(picture, middle, BESIDE[1])
        above, below = (seen[side].mean(0) for side in (away <= -BESIDE[0], away >= BESIDE[0]))
        behind = above + share * (below - above)
        fit.add_many(behind[:, free], seen[np.abs(away) <= ROPE][:, free])
    lets, shines = (v[:, 0] for v in fit.solved())
    lets = np.where(np.abs(np.arange(-ROPE, ROPE + 1)) < ROPE, lets, 1)
    at = np.arange(height)[:, None] - middle + ROPE
    inside = (at >= 0) & (at <= 2 * ROPE) & (x >= places[0, 0]) & (x <= places[-1, 0])
    _bridge(through, inside), _bridge(own, inside)  # a seam goes on behind the rope
    its = np.interp(at, np.arange(2 * ROPE + 1), lets)
    light_of = np.stack([np.interp(at, np.arange(2 * ROPE + 1), shines[:, c]) for c in range(3)], -1)
    own[inside] = own[inside] * its[inside][:, None] + light_of[inside]
    through[inside] *= its[inside]


def _bridge(values: np.ndarray, gap: np.ndarray) -> None:
    """In every column the part that `gap` (H, W) marks, from what is above and below it."""
    rows = np.arange(len(gap))[:, None]
    first, last = gap.argmax(0), len(gap) - 1 - gap[::-1].argmax(0)
    share = (rows - first + 1) / (last - first + 2)
    column = np.arange(gap.shape[1])
    above, below = values[np.maximum(first - 1, 0), column], values[np.minimum(last + 1, len(gap) - 1), column]
    above, below = above.copy(), below.copy()
    above[first == 0], below[last == len(gap) - 1] = below[first == 0], above[last == len(gap) - 1]
    share = share[..., None] if values.ndim == 3 else share
    values[gap] = (above + share * (below - above))[gap]


def _shut(pictures: Sequence[np.ndarray]) -> np.ndarray:
    """(H, W) the frame at the picture's rim: it hardly changes though a car goes by."""
    change = np.std([cv2.GaussianBlur(picture.astype(np.float32), (0, 0), 1.0) for picture in pictures], 0).max(-1)
    inner = np.zeros(change.shape, bool)
    inner[RIM[0] : -RIM[0], RIM[1] : -RIM[1]] = True
    shut = (change < STILL * np.median(change)) & ~inner
    return cv2.morphologyEx(shut.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8)) > 0


def haze(darkest: np.ndarray, taken: np.ndarray, part: int = 8) -> np.ndarray:
    """(H, W, 3) the light that dust on the glass adds: what is left where the darkest things of the whole film pass. `taken` (H, W): where
    something else is on the glass."""
    height, width = taken.shape
    size = (width // part, height // part)
    clean = cv2.resize((~taken).astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.99
    dark = np.where(clean[..., None], cv2.resize(darkest, size, interpolation=cv2.INTER_AREA), 1e3)
    least = cv2.erode(dark, np.ones((size[0] // 4 | 1,) * 2, np.uint8), borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(cv2.GaussianBlur(least, (0, 0), size[0] / 12), (width, height), interpolation=cv2.INTER_LINEAR)


class Lines:
    """seen = through * behind + own over many pictures; `through` is the same for all colours, and nothing shines darkness."""

    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.count = np.zeros(shape[:2], np.float64)
        self.x, self.y, self.xx, self.xy = (np.zeros(shape, np.float64) for _ in range(4))

    def add(self, behind: np.ndarray, seen: np.ndarray, weight: np.ndarray) -> None:
        """`behind` (H, W, 3) may be NaN where nobody knows it; `weight` (H, W): how much this picture counts."""
        weight = np.where(np.isfinite(behind).all(-1), weight, 0)
        self.count += weight
        behind = np.nan_to_num(behind)
        for total, values in ((self.x, behind), (self.y, seen), (self.xx, behind * behind), (self.xy, behind * seen)):
            total += weight[..., None] * values

    def add_many(self, behind: np.ndarray, seen: np.ndarray) -> None:
        """Every column is a picture of its own."""
        self.count += behind.shape[1]
        for total, values in ((self.x, behind), (self.y, seen), (self.xx, behind * behind), (self.xy, behind * seen)):
            total += values.sum(1, keepdims=True)

    def solved(self, most: np.ndarray | float = np.inf, noise: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
        """(H, W) and (H, W, 3). `most`: what its own light cannot be more than, such as the darkest that was ever seen there. `noise`: where
        what lies behind varies by less than this, summed over the colours, the thing is taken for one that keeps light out."""
        count = np.maximum(self.count, 1e-9)[..., None]
        x, y, xx, xy = (total / count for total in (self.x, self.y, self.xx, self.xy))
        spread, both = np.maximum(xx - x * x, 0).sum(-1), (xy - x * y).sum(-1)
        slope = np.clip((both + noise) / (spread + noise), 0, 1)
        own = np.clip(y - slope[..., None] * x, 0, most)
        return np.clip((xy - own * x).sum(-1) / np.maximum(xx.sum(-1), 1e-12), 0, 1), own
