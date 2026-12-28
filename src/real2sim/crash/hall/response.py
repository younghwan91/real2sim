"""What the camera made of the light: where its sensor is full and how its colours are mixed afterwards, how long the shutter was open, and
how soft its pictures are.

On a grey floor of any brightness one sees how a sensor fills up: one channel stops while the others go on. A matrix that sharpens colours
comes after it, so the full channel even falls again, and a very bright white gets the colour of the others.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

from ...contract import CameraProfile, Refused, geom
from ...plate.edges import measure
from ...plate.lens import blur_of

STEPS = np.concatenate([[0.05, 0.08, 0.12, 0.17], np.arange(0.22, 0.99, 0.03)])  # classes of brightness
MANY = 40  # pixels of a class
GREY = 0.05  # by which a painted grey may lean to red or blue
SPILL = 0.1  # of the full channel into the others: no more than the greys ask for
FINE = 4  # places per pixel at which a smear is made
LEFT = 0.05  # share of a patch that a smear may leave unexplained: mirror images of lamps run over the paint


def curve(black: float) -> list[float]:
    """`CameraProfile.curve` of a file in which scene light up to `black` has level 0 and white is where it was."""
    return (black + (1 - black) * geom.srgb_to_linear(np.arange(256) / 255)).tolist() if black else []


def from_black(noise: Sequence[float], black: float) -> list[float]:
    """`CameraProfile.noise` for a file with this `curve`, from the variance a * x + b that its own light has where level 0 is taken for 0."""
    a, b = noise
    return [float((1 - black) * a), float((1 - black) ** 2 * b - (1 - black) * a * black)]


def response(
    light: np.ndarray, greys: Sequence[np.ndarray], full: np.ndarray
) -> tuple[list[float], list[list[float]], float]:
    """`limit` and `colors` of `CameraProfile`, and by how many levels rms they miss the greys. `light` (H, W, 3): the file's own linear
    light; `greys`: masks (H, W), each of one grey surface that is lit unevenly; `full` (3,): the colour of what is far too bright.

    Taken for granted: grey is grey in scene light, and of the full channel red alone spills over into others."""
    even = cv2.GaussianBlur(light[..., 1] ** 2, (0, 0), 2) - cv2.GaussianBlur(light[..., 1], (0, 0), 2) ** 2 < 2e-4
    rows = []
    for number, grey in enumerate(greys):
        some = light[grey & even]
        for low, high in itertools.pairwise(STEPS):
            one = some[(some[:, 1] >= low) & (some[:, 1] < high)]
            if len(one) >= MANY:
                rows.append((number, *np.median(one, 0), min(len(one), 2000)))
    path = np.array(rows).reshape(-1, 5)
    if len(path) < 12 or path[:, 2].max() < 0.55 or path[:, 2].min() > 0.42:
        raise Refused("no_grey_ramp", f"{len(path)} kinds of grey; it takes a grey surface from dark to nearly white")
    surface, seen, weight = path[:, 0].astype(int), path[:, 1:4], np.sqrt(path[:, 4] / 2000)

    def matrix(v: np.ndarray) -> np.ndarray:
        own, blue = v[:2]
        return np.array([[1 + own, -own / 2, -own / 2], [0, 1, 0], [-blue, 0, 1 + blue]])

    def shown(v: np.ndarray) -> np.ndarray:
        tint = v[5:].reshape(-1, 2)[surface]
        scene = seen[:, 1:2] * np.column_stack([tint[:, 0], np.ones(len(tint)), tint[:, 1]])
        return np.minimum(scene, v[2:5]) @ matrix(v).T

    level = lambda x: 255 * geom.linear_to_srgb(np.clip(x, 0, 2))

    def off(v: np.ndarray) -> np.ndarray:
        ramp = (level(shown(v)) - level(seen)) * weight[:, None]
        white = level(matrix(v) @ v[2:5]) - level(full)
        return np.concatenate([ramp.ravel(), white, (v[5:] - 1) / GREY, v[:2] / SPILL])

    low = np.concatenate([[0, 0, 0.1, 0.1, 0.1], np.full(2 * len(greys), 0.7)])
    high = np.concatenate([[1, 1.5, 1.2, 1.2, 1.2], np.full(2 * len(greys), 1.4)])
    red = float(np.clip(seen[:, 0].max(), 0.2, 1))
    starts = [
        np.concatenate([[0.1, blue, red, full[1], (full[2] + blue * red) / (1 + blue)], np.ones(2 * len(greys))])
        for blue in (0.05, 0.3, 0.6)  # each with the limit of blue that gives the white of the film
    ]
    fits = [least_squares(off, start, bounds=(low, high), loss="soft_l1") for start in starts]
    v = min(fits, key=lambda fit: fit.cost).x
    miss = float(np.sqrt(np.mean((level(shown(v)) - level(seen)) ** 2)))
    return [float(x) for x in v[2:5]], matrix(v).tolist(), miss


def reddened(
    colors: Sequence[Sequence[float]], full: np.ndarray, light: np.ndarray, many: int = 1000
) -> tuple[list[float], list[list[float]]]:
    """`limit` and `colors` of a camera of the same make as one with these `colors`, whose own file shows `full` (3,) for whatever is far too
    bright. A sensor that is full in red gives no more than white has, so where red things in the `light` (N, 3) of the file are redder than
    that, green and blue were taken off red afterwards, and by how much follows. Without red things the matrix stays."""
    matrix = np.array(colors, float)
    red = light[light[:, 0] > 1.7 * light[:, 1:].max(1)]
    if len(red) >= many:
        top = np.median(red[red[:, 0] >= np.percentile(red[:, 0], 80)], 0)
        less = (full[1] - top[1]) + (full[2] - top[2]) / matrix[2, 2]  # of green and blue in the sensor's own numbers
        spill = max(float((top[0] - full[0]) / less), -matrix[0, 1])
        matrix[0] = 1 + 2 * spill, -spill, -spill
    return [float(x) for x in np.linalg.solve(matrix, full)], matrix.tolist()


def shutter(film: np.ndarray, maps: np.ndarray, moving: Sequence[int], resting: Sequence[int], mask: np.ndarray,
            camera: CameraProfile) -> tuple[float, float]:  # fmt: skip
    """For how much of the time from one picture to the next the shutter is open, and by how much single readings differ. Marks on the car
    while it stands nearly still are smeared until they look as at full speed. `maps` (F, 2, 3): similarity from the picture in which `mask`
    (H, W) holds the marks to every picture of the film."""
    still = resting[len(resting) // 2]
    whole = lambda f: np.vstack([maps[f], [0.0, 0.0, 1.0]])
    onto = lambda f: whole(still) @ np.linalg.inv(whole(f))  # from picture f to the resting one
    size = film.shape[2], film.shape[1]

    def laid(f: int) -> np.ndarray:
        green = camera.to_linear(film[f] / 255)[..., 1].astype(np.float32)
        return cv2.warpAffine(green, onto(f)[:2], size, flags=cv2.INTER_LANCZOS4)

    rest = np.mean([laid(f) for f in resting], 0)
    marks = _marks(rest, cv2.warpAffine(mask.astype(np.uint8), maps[still], size) > 0)
    shares = []
    for f in moving:
        now = laid(f)
        for here in marks:
            width, left = _smear(rest[here], now[here])
            if left > LEFT:
                continue
            middle = np.array([(here[1].start + here[1].stop) / 2, (here[0].start + here[0].stop) / 2, 1.0])
            its = np.linalg.inv(whole(still)) @ middle
            shares.append(width * 2 / np.linalg.norm((whole(f + 1) - whole(f - 1)) @ its))
    if len(shares) < 8:
        raise Refused("no_marks", "the car has no marks on which it can be seen how long the shutter was open")
    low, half, high = np.percentile(shares, [25, 50, 75])
    return float(half), float((high - low) / 2)


def _marks(
    light: np.ndarray, mask: np.ndarray, size: tuple[int, int] = (72, 48), most: int = 8
) -> list[tuple[slice, slice]]:
    """Rectangles inside the mask with strong upright edges, one beside the other: along these the car's way can be seen."""
    strong = cv2.boxFilter(np.abs(cv2.Sobel(light, cv2.CV_32F, 1, 0)), -1, size)
    strong[cv2.boxFilter(mask.astype(np.float32), -1, size) < 0.999] = 0
    found = []
    while len(found) < most and strong.max() > 0:
        y, x = np.unravel_index(int(np.argmax(strong)), strong.shape)
        found.append((slice(y - size[1] // 2, y + size[1] // 2), slice(x - size[0] // 2, x + size[0] // 2)))
        strong[max(y - size[1], 0) : y + size[1], max(x - size[0], 0) : x + size[0]] = 0
    return found


def _smear(rest: np.ndarray, now: np.ndarray) -> tuple[float, float]:
    """px, how far along x `rest` has to be drawn out to look like `now`, and the share of the picture that this leaves unexplained;
    brightness and a small shift are free."""
    inner = np.s_[4:-4, 10:-10]
    height, width = rest.shape
    wide = cv2.resize(
        rest, (width * FINE, height), interpolation=cv2.INTER_LANCZOS4
    )  # a box of 2.2 px on whole pixels is too wide
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))

    def off(v: np.ndarray) -> np.ndarray:
        half = abs(v[0]) * FINE / 2
        reach = int(np.ceil(half + 0.5))
        kernel = np.clip(half + 0.5 - np.abs(np.arange(-reach, reach + 1)), 0, 1)
        drawn = cv2.filter2D(
            wide, -1, (kernel / kernel.sum())[None].astype(np.float32), borderType=cv2.BORDER_REPLICATE
        )
        at = ((x + 0.5 - v[1]) * FINE - 0.5).astype(np.float32), (y - v[2]).astype(np.float32)
        drawn = cv2.remap(drawn, *at, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        a, b = drawn[inner].ravel(), now[inner].ravel()
        base = np.column_stack([a, np.ones_like(a)])
        return base @ np.linalg.lstsq(base, b, rcond=None)[0] - b

    starts = [[width, 0.0, 0.0] for width in (1.0, 3.0, 5.0, 7.0)]
    fits = [least_squares(off, v, diff_step=0.03, x_scale=[1, 0.3, 0.3], max_nfev=30) for v in starts]
    best = min(fits, key=lambda fit: fit.cost)
    return abs(float(best.x[0])), float(np.mean(best.fun**2) / max(now[inner].var(), 1e-9))


def softness(picture: np.ndarray, lines: Sequence[np.ndarray]) -> float | None:
    """px, sigma of the blur of straight edges of things that stand still. `picture` (H, W, 3) levels; `lines`: the two ends of each edge in
    the picture (2, 2)."""
    height, width = picture.shape[:2]
    inside = lambda end: (end > 10).all() and end[0] < width - 10 and end[1] < height - 10
    found = [measure(picture, *(line[0] + share * (line[1] - line[0]) for share in (0.15, 0.85))) for line in lines if all(map(inside, line))]  # fmt: skip
    return blur_of([edge for edge in found if edge])
