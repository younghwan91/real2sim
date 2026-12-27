"""By how much one picture of an outline is softer than another picture of it.

The answer is the blur that the sharper one needs to come closest to the other. Compared is how brightness changes
across the outline, not brightness itself: so either side of it may be brighter or darker, and a shadow or a light
line beside it hardly counts. The outline may also lie a little beside its place. Small numbers need care: a Gaussian
that is only sampled at the pixels adds 0.09 px where it says 0.3, and a picture moved by half a pixel gets softer by
0.2 px. So the blur here is exact, and each picture moves half of the way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

FIRST = 0.81  # px², a blur that both pictures get before: it takes away noise and what is finer than the pixels
MOST, ASIDE = 9.0, 2.0  # the largest blur looked for in px², and how far an outline may lie beside its place in px
TELLS = 0.3  # an outline of which no blur explains more than this says nothing about blur
GREY = np.array([0.2126, 0.7152, 0.0722])  # as video files split a colour, BT.709


@dataclass(frozen=True)
class Strip:
    """The pixels beside a straight outline, in a cut-out of both pictures."""

    y: np.ndarray
    x: np.ndarray
    along: np.ndarray  # 0 to 1 from one end of the outline to the other
    inside: np.ndarray  # px from it, above zero on the body
    normal: np.ndarray  # (2,) x and y of the way to the inside, of length 1
    apart: np.ndarray  # px by which the outline of the second picture is expected further inside than that of the first


class _Cut:
    """A cut-out that can be read between its pixels, after any blur: how much each channel rises across the outline."""

    def __init__(self, picture: np.ndarray, normal: np.ndarray):
        height, width, _ = picture.shape
        self.normal, self.waves = normal, dctn(picture.astype(float), axes=(0, 1))
        rows, columns = ((np.pi * np.arange(n) / n) ** 2 for n in (height, width))
        self.fine = (rows[:, None] + columns)[..., None]

    def read(self, blur: float, y: np.ndarray, x: np.ndarray, aside: np.ndarray) -> np.ndarray:
        """At points that lie `aside` px further inside than x, y."""
        soft = idctn(self.waves * np.exp(-0.5 * (blur + FIRST) * self.fine), axes=(0, 1))
        rise = self.normal[1] * np.gradient(soft, axis=0) + self.normal[0] * np.gradient(soft, axis=1)
        at = [y + self.normal[1] * aside, x + self.normal[0] * aside]
        return np.stack([map_coordinates(rise[..., c], at, mode="nearest") for c in range(rise.shape[2])], -1)


def split(levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., 3) display levels -> (..., 1) brightness and (..., 2) colour, as a video file keeps them apart."""
    grey = levels @ GREY
    colour = [(levels[..., 2] - grey) / (2 * (1 - GREY[2])), (levels[..., 0] - grey) / (2 * (1 - GREY[0]))]
    return grey[..., None], np.stack(colour, -1)


def needed(first: np.ndarray, second: np.ndarray, strip: Strip) -> tuple[float, float]:
    """The variance in px² of the blur that the first picture (H, W, C) needs to look like the second, below zero when
    it is the second that needs it; and the share of the outline that no blur explains. Noise asks for a little blur
    both ways, so one way is taken from the other."""
    cuts = _Cut(first, strip.normal), _Cut(second, strip.normal)
    ways = _blur(*cuts, strip, strip.apart), _blur(*cuts[::-1], strip, -strip.apart)
    return ways[0][0] - ways[1][0], min(ways[0][1], ways[1][1])


def _blur(sharp: _Cut, other: _Cut, strip: Strip, apart: np.ndarray) -> tuple[float, float]:
    def at(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        half = (apart + p[1] + p[2] * (strip.along - 0.5)) / 2
        return sharp.read(p[0], strip.y, strip.x, -half), other.read(0, strip.y, strip.x, half)

    def left_over(p: np.ndarray) -> np.ndarray:
        got, want = at(p)
        fits = [np.stack([g, np.ones_like(g)], -1) for g in got.T]
        return np.concatenate([w - a @ np.linalg.lstsq(a, w, rcond=None)[0] for a, w in zip(fits, want.T, strict=True)])

    limits = [0, -ASIDE, -ASIDE], [MOST, ASIDE, ASIDE]
    found = least_squares(left_over, [0.2, 0, 0], bounds=limits, x_scale=0.3, xtol=1e-3, ftol=1e-4, max_nfev=15)
    want = at(found.x)[1]
    return float(found.x[0]), float(np.sqrt((found.fun**2).sum() / max(((want - want.mean(0)) ** 2).sum(), 1e-9)))


def together(needs: list[tuple[float, float]]) -> tuple[float, float] | None:
    """The blur in px² that several outlines ask for, and its error; None when too few can tell. An outline counts the
    less the more of it no blur explains: a shadow or a gap that only one picture has would otherwise pass for
    blur."""
    if sum(left < TELLS for _, left in needs) < 3:
        return None
    blur, left = np.array(sorted(needs)).T
    weight = 1 / np.maximum(left, 0.1) ** 2
    middle = blur[np.searchsorted(np.cumsum(weight), weight.sum() / 2)]
    return float(middle), float(1.25 * np.sqrt((weight**2 * (blur - middle) ** 2).sum()) / weight.sum())


def pixels(blur: float) -> float:
    """A variance as a sigma in px, with its sign."""
    return float(np.sign(blur) * np.sqrt(abs(blur)))
