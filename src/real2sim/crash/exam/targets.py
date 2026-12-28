"""Round targets in four quarters, dark and light by turns, as laboratories stick them on a car: found in one picture, followed through the film.

A target is two straight edges that cross at its middle. Both edges, their blur and the light on each quarter are fitted to the pixels of the
disc, so the middle is known to a few hundredths of a pixel. Motion blur is alike on both sides of an edge and does not move it; a lamp that
shines in one quarter has a level of its own, and its rim counts for little.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

RINGS = (6.0, 8.0, 11.0, 15.0, 20.0)  # px, radii at which quarters are looked for
SMALLEST = 8.0  # px radius
INSIDE = 0.85  # of the radius: the pixels that the fit looks at
ALIKE = 0.9  # correlation with the model from which on something is a target
FOLLOWED = 0.75  # the same for one that is known: a lamp may shine in it for a while
DONE = 0.002  # px: a fit whose last step was shorter stops
JUMP, DIM = 3.0, 0.3  # px: farther from where it was going, or less sure than this, it is another thing
HIDDEN = 15  # pictures
FASTEST = 12.0  # px a picture
SAID = (
    2.0,
    0.03,
)  # what a fit says of its error, times the first, with the second, px, beside it: so much places scatter about a smooth way
X, Y, A, B, S, R, MEAN, RIGHT, DOWN, ONE, TWO, BOTH = range(12)  # the numbers of one fit


@dataclass(frozen=True)
class Cross:
    """One target in one picture."""

    x: float  # px of its middle; 0.5 is the middle of the first pixel
    y: float
    radius: float  # px
    turn: tuple[float, float]  # rad: directions across its two edges
    blur: tuple[float, float] = (1.0, 1.0)  # px, sigma of each edge
    contrast: float = (
        0.0  # half the step from the lighter of the dark quarters to the darker of the light ones; below 0: no target
    )
    sigma: float = np.inf  # px, of x and of y alike, from what the model leaves in this picture
    alike: float = 0.0  # correlation with the model


def find(gray: np.ndarray, least: float = 20.0) -> list[Cross]:
    """All targets in a picture (H, W), from left to right. `least` is the smallest half step between dark and light."""
    import cv2

    gray = np.asarray(gray, np.float32)
    best, at = np.zeros(gray.shape, np.float32), np.zeros(gray.shape, np.float32)
    for r in RINGS:
        share = np.minimum(_quarters(gray, 0.5 * r, least), _quarters(gray, 0.85 * r, least))
        best, at = np.where(share > best, share, best), np.where(share > best, r, at)
    peak = (best == cv2.dilate(best, np.ones((9, 9)))) & (best > 0.75)
    seen: list[Cross] = []
    for r in RINGS:
        guesses = [_guess(gray, x + 0.5, y + 0.5, r) for y, x in np.argwhere(peak & (at == r))]
        crossed = [c for c in fit(gray, guesses) if c.contrast >= least and c.alike >= ALIKE and _square(c)]
        for made in (fit(gray, [replace(c, radius=_reach(gray, c))])[0] for c in crossed):
            apart = all(np.hypot(made.x - c.x, made.y - c.y) > max(made.radius, c.radius) for c in seen)
            if is_target(made, least) and apart:
                seen.append(made)
    return sorted(seen, key=lambda c: c.x)


def is_target(c: Cross, least: float) -> bool:
    sharp = max(c.blur) < 0.3 * c.radius and c.sigma < 0.1
    return c.radius >= SMALLEST and _square(c) and sharp and c.contrast >= least and c.alike >= ALIKE


def _square(c: Cross) -> bool:
    """Its edges cross at 60 to 120 degrees."""
    return bool(abs(np.cos(c.turn[0] - c.turn[1])) < 0.5)


def _quarters(gray: np.ndarray, r: float, least: float) -> np.ndarray:
    """(H, W) share of what changes around a ring that changes twice a turn, as quarters do; 0 where hardly anything changes."""
    import cv2

    angle = 2 * np.pi * np.arange(16) / 16
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    ring = np.stack([
        cv2.warpAffine(gray, np.array([[1, 0, r * np.cos(a)], [0, 1, r * np.sin(a)]], np.float32), gray.shape[::-1],
                       flags=flags, borderMode=cv2.BORDER_REPLICATE)
        for a in angle
    ])  # fmt: skip
    ring -= ring.mean(0)
    twice = np.abs(np.tensordot(np.exp(-2j * angle), ring, 1)) * 2 / len(ring)
    return np.where(twice > least, twice**2 / 2 / np.maximum((ring**2).mean(0), 1e-6), 0)


def _around(gray: np.ndarray, x: float, y: float, r: float, n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """(angles, the picture there) on a ring."""
    import cv2

    angle = 2 * np.pi * (np.arange(n) + 0.5) / n
    at = [np.asarray(v - 0.5, np.float32).reshape(-1, 1) for v in (x + r * np.cos(angle), y + r * np.sin(angle))]
    return angle, cv2.remap(gray, *at, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def _guess(gray: np.ndarray, x: float, y: float, r: float) -> Cross:
    """The edges from the phase of what changes twice a turn."""
    angle, ring = _around(gray, x, y, 0.7 * r)
    light = -np.angle((ring * np.exp(-2j * angle)).sum()) / 2  # the direction in which it is lightest
    return Cross(x, y, r, (light - np.pi / 4, light + np.pi / 4))


def _reach(gray: np.ndarray, cross: Cross) -> float:
    """The radius, px, at which the quarters end."""
    radius = 0.6 * cross.radius
    for r in np.arange(radius, 40.0, 0.5):
        angle, ring = _around(gray, cross.x, cross.y, r)
        want = np.sign(np.cos(angle - cross.turn[0]) * np.cos(angle - cross.turn[1]))
        if ring.std() < 1 or np.corrcoef(ring, want)[0, 1] < 0.75:
            break
        radius = r
    return float(radius)


def follow(
    read: Callable[[int], np.ndarray], count: int, start: int, crosses: Sequence[Cross]
) -> list[list[Cross | None]]:
    """Every target in each of `count` pictures, from the picture `start` to both ends; None where it is not seen. `read(k)` gives picture k as
    grey values (H, W). A target that is hidden for a while is looked for where it was going, for `HIDDEN` pictures."""
    first = [_speed(read(start - 1), c) for c in crosses]  # px a picture
    rows: list[list[Cross | None]] = [[None] * len(crosses) for _ in range(count)]
    rows[start] = list(crosses)
    for step in (-1, 1):
        now, speed, lost = list(crosses), [step * v for v in first], [0] * len(crosses)
        for k in range(start + step, count if step > 0 else -1, step):
            guesses = [replace(c, x=c.x + v[0], y=c.y + v[1]) for c, v in zip(now, speed)]
            for n, (was, guess, made) in enumerate(zip(now, guesses, fit(read(k), guesses))):
                if lost[n] > HIDDEN:
                    continue
                near = np.hypot(made.x - guess.x, made.y - guess.y) < JUMP
                if near and made.sigma < DIM and made.alike > FOLLOWED and made.contrast > 0:
                    moved = np.array([made.x - was.x, made.y - was.y]) / (lost[n] + 1)
                    speed[n] = (speed[n] + moved) / 2
                    now[n], rows[k][n], lost[n] = made, made, 0
                else:
                    now[n], lost[n] = replace(guess, blur=was.blur, turn=was.turn), lost[n] + 1
    return rows


def _speed(before: np.ndarray, cross: Cross) -> np.ndarray:
    """(2,) px a picture: where the target was one picture earlier, looked for up to `FASTEST` to either side and a little up and down."""
    tries = [
        replace(cross, x=cross.x - dx, y=cross.y - dy)
        for dx in np.arange(-FASTEST, FASTEST + 1, 1.5)
        for dy in (-1.5, 0, 1.5)
    ]
    made = [c for c in fit(before, tries) if c.alike > ALIKE and c.sigma < DIM and c.contrast > cross.contrast / 2]
    if not made:
        return np.zeros(2)
    best = min(made, key=lambda c: c.sigma)
    return np.array([cross.x - best.x, cross.y - best.y])


def fit(gray: np.ndarray, guesses: Sequence[Cross], steps: int = 15) -> list[Cross]:
    """Every guess moved to where its two edges cross in this picture (H, W)."""
    if not guesses:
        return []
    look = _Discs(gray, guesses)
    p = np.array([[c.x, c.y, *c.turn, *np.log(c.blur), *[0.0] * 6] for c in guesses], float)
    last, best, damp = p, np.full(len(p), np.inf), np.full(len(p), 1e-3)
    normal, pull = np.zeros((len(p), 12, 12)), np.zeros((len(p), 12))
    for k in range(steps):
        value, rows, weight = look.model(p)
        left = look.patch - value
        weight = weight * _calm(left, weight)
        cost = (weight * left**2).sum(1) / np.maximum(weight.sum(1), 1)
        better = cost <= best * 1.02
        weighted = np.swapaxes(rows * weight[..., None], 1, 2)
        normal = np.where(better[:, None, None], weighted @ rows, normal)
        pull = np.where(better[:, None], (weighted @ left[..., None])[..., 0], pull)
        last, best = np.where(better[:, None], p, last), np.where(better, cost, best)
        damp = np.where(better, damp / 5, damp * 10).clip(1e-7, 1e6)
        diagonal = np.einsum("nii->ni", normal) * damp[:, None] + 1e-6
        step = np.linalg.solve(normal + np.einsum("ni,ij->nij", diagonal, np.eye(12)), pull[..., None])[..., 0]
        step[:, X : Y + 1] = step[:, X : Y + 1].clip(-2, 2)
        step[:, A : R + 1] = step[:, A : R + 1].clip(-0.3, 0.3)
        p = last + step
        p[:, S : R + 1] = p[:, S : R + 1].clip(np.log(0.3), np.log(8))
        if k > 2 and better.all() and np.abs(step[:, X : Y + 1]).max() < DONE:  # the first steps only find the light
            break
    return look.judge(last, guesses)


def _calm(left: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Less weight for pixels that no target explains, such as the rim of a lamp's mirror image: Tukey's, from three times the usual on."""
    usual = np.sqrt((weight * left**2).sum(1) / np.maximum(weight.sum(1), 1))[:, None]
    return (1 - (left / np.maximum(4 * usual, 8)) ** 2).clip(0, 1) ** 2


class _Discs:
    """The P pixels around each of N targets in one picture, and what the model says about them."""

    def __init__(self, gray: np.ndarray, guesses: Sequence[Cross]) -> None:
        high, wide = gray.shape
        self.radius = np.array([c.radius for c in guesses]) * INSIDE
        reach = int(np.ceil(self.radius.max())) + 3
        near = np.arange(-reach, reach + 1)
        right, down = (x.ravel() for x in np.meshgrid(near, near))
        columns, rows = (np.array([[int(at)] for at in ats]) for ats in zip(*((c.x, c.y) for c in guesses)))
        columns, rows = columns + right, rows + down
        self.inside = (columns >= 0) & (columns < wide) & (rows >= 0) & (rows < high)
        self.patch = np.asarray(gray[rows.clip(0, high - 1), columns.clip(0, wide - 1)], float)
        self.x, self.y = columns + 0.5, rows + 0.5

    def model(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Value (N, P), its slopes (N, P, 12) and how much each pixel counts (N, P)."""
        from scipy.special import erf

        at = lambda k: p[:, k, None]
        dx, dy = self.x - at(X), self.y - at(Y)
        weight = self.inside * np.clip(self.radius[:, None] - np.hypot(dx, dy) + 0.5, 0, 1)
        edges = []
        for turn, blur in ((A, S), (B, R)):
            c, s, b = np.cos(at(turn)), np.sin(at(turn)), np.exp(at(blur))
            d = (c * dx + s * dy) / b
            bell = np.sqrt(2 / np.pi) * np.exp(-(d**2) / 2)
            edges.append((erf(d / np.sqrt(2)), -bell * c / b, -bell * s / b, bell * (c * dy - s * dx) / b, -bell * d))
        (one, *of_one), (two, *of_two) = edges
        by_one, by_two = at(ONE) + at(BOTH) * two, at(TWO) + at(BOTH) * one
        value = at(MEAN) + at(RIGHT) * dx + at(DOWN) * dy + at(ONE) * one + at(TWO) * two + at(BOTH) * one * two
        slopes = [
            by_one * of_one[0] + by_two * of_two[0] - at(RIGHT), by_one * of_one[1] + by_two * of_two[1] - at(DOWN),
            by_one * of_one[2], by_two * of_two[2], by_one * of_one[3], by_two * of_two[3],
            np.ones_like(dx), dx, dy, one, two, one * two,
        ]  # fmt: skip
        return value, np.stack(slopes, -1), weight

    def judge(self, p: np.ndarray, guesses: Sequence[Cross]) -> list[Cross]:
        value, rows, weight = self.model(p)
        left = self.patch - value
        full = weight.sum(1) > 0.7 * np.pi * self.radius**2  # or it leaves the picture
        calm = weight * _calm(left, weight)
        ata = np.swapaxes(rows * calm[..., None], 1, 2) @ rows + 1e-6 * np.eye(12)
        noise = (calm * left**2).sum(1) / np.maximum(calm.sum(1) - 12, 1)
        spread = np.linalg.inv(ata)[:, :2, :2].trace(axis1=1, axis2=2) / 2
        about = lambda q: q - ((weight * q).sum(1) / np.maximum(weight.sum(1), 1))[:, None]
        q, v = about(self.patch), about(value)
        inner = lambda a, b: (weight * a * b).sum(1)
        alike = np.where(full, inner(q, v) / np.sqrt(np.maximum(inner(q, q) * inner(v, v), 1e-9)), 0)
        contrast = p[:, BOTH] - np.maximum(np.abs(p[:, ONE] + p[:, TWO]), np.abs(p[:, ONE] - p[:, TWO]))
        return [
            replace(
                c, x=float(p[n, X]), y=float(p[n, Y]), turn=(float(p[n, A]), float(p[n, B])),
                blur=(float(np.exp(p[n, S])), float(np.exp(p[n, R]))), contrast=float(contrast[n]),
                sigma=float(np.sqrt(max(spread[n] * noise[n], 0))), alike=float(alike[n]),
            )
            for n, c in enumerate(guesses)
        ]  # fmt: skip
