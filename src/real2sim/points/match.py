"""Puts followed places right to a fraction of a pixel, by the picture in which they were chosen.

A tracker says about where a place is. Around that spot the window from the start picture is laid over the new picture and moved
until they agree. The window does not only shift: it stretches and bends as the places around it have moved, because on a thing
that turns or bends a stiff window ends up beside its place by half the curvature times its size squared. Light may grow or fade
and may slope across the window, which is what happens when a surface turns. Every picture is matched on its own, so no error is
carried on from one to the next.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

RADIUS, STEP = 10, 2  # px: a round window, read at every second pixel
ROUNDS, TURNS = 8, 2  # steps of one match; and how often the bend is read again from places that were put right
FAR = 2.0  # px: a match further off than this from where the tracker is has found something else
LIKE = 0.8  # the least likeness (correlation) of a window with what it lies on
NEIGHBOURS = 20
REACH = 12.0  # px, at least: closer places share their windows and so their errors, and tell little about a stretch
SPREAD = 1.6  # the neighbours lie up to so many times that far
GREY = np.float32([0.299, 0.587, 0.114])


def soften(frame: np.ndarray) -> np.ndarray:
    """(H, W) grey, a little blurred: read between its pixels it is the same picture wherever it is read."""
    return cv2.GaussianBlur(frame @ GREY, (0, 0), 0.7)


def sharpen(
    grey: list[np.ndarray], mask: np.ndarray, uv: np.ndarray, start: int, path: np.ndarray, seen: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the windows of one thing's places agree with the pictures, (F, N, 2) px. Then (F, N) px of doubt: how far a window
    would have to lie beside its place to explain all that does not agree, infinite where nothing could be matched and the
    tracker's own place stays. And (F, N) px by which the bend moved the middle of a window, for a bend is only known so well.
    `grey` are the frames after `soften`, `mask` (F, H, W) shows the thing, `uv` (N, 2) are the places in the frame `start`."""
    path, doubt, bow = path.copy(), np.full(path.shape[:2], np.inf), np.zeros(path.shape[:2])
    windows, around = Windows(grey[start], mask[start], uv), Around(uv)

    def one(f: int) -> None:
        known = np.isfinite(path[f, :, 0]) & seen[f]
        at = np.where(known[:, None], path[f], 0)
        best, found = at, np.zeros(len(uv), bool)
        for _ in range(TURNS):
            best = np.where(found[:, None], best, at)
            _, lie, _ = around.fit(best, known)
            best, like, unsure = windows.match(grey[f], mask[f], best, lie)
            found = known & (like >= LIKE) & (np.linalg.norm(best - at, axis=1) < FAR)
        path[f, found], doubt[f, found] = best[found], unsure[found]
        bow[f] = np.linalg.norm(windows.middle @ lie, axis=-1)

    with ThreadPoolExecutor(min(4, cv2.getNumThreads())) as pool:
        list(pool.map(one, range(len(grey))))
    path[start], doubt[start] = uv, 0
    return path, doubt, bow


class Around:
    """What the neighbours of each place have done since the start: where they put it, and how its surroundings lie now."""

    def __init__(self, uv: np.ndarray) -> None:
        count = min(NEIGHBOURS, len(uv) - 1)
        apart = np.linalg.norm(uv[:, None] - uv[None], axis=-1)
        order = np.argsort(apart, 1)[:, 1:]
        far = np.take_along_axis(apart, order, 1)
        self.reach = np.maximum(far[:, min(7, count - 1)], REACH)[:, None]  # the eighth neighbour, but not too near
        within = np.maximum((far < SPREAD * self.reach).sum(1), count)[:, None]
        pick = ((np.arange(count) + 0.5) / count * within).astype(int)  # `count` of them, near and far alike
        self.uv, self.near, far = uv, np.take_along_axis(order, pick, 1), np.take_along_axis(far, pick, 1)
        self.weight = np.exp(-((far / self.reach) ** 2) / 2)
        beside = (uv[self.near] - uv[:, None]) / self.reach[..., None]
        self.terms = np.concatenate([np.ones((*beside.shape[:2], 1)), _terms(beside)], -1)  # (N, count, 6)
        self.unit = np.concatenate([self.reach] * 2 + [self.reach**2] * 3, 1)[..., None]

    def fit(self, at: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(N, 2) px where the known neighbours put each place, (N, 5, 2) the lie of its surroundings, (N,) how many speak."""
        weight = self.weight * known[self.near]
        moved = np.where(known[self.near][..., None], at[self.near] - self.uv[self.near], 0)
        weighed = np.swapaxes(self.terms * weight[..., None], 1, 2)
        stiff = np.diag([1e-5, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2])  # with few neighbours nothing stretches or bends
        fit = np.linalg.solve(weighed @ self.terms + stiff, weighed @ moved)
        lie = fit[:, 1:] / self.unit
        lie[:, :2] += np.eye(2)
        return self.uv + fit[:, 0], lie, weight.sum(1)


class Windows:
    """The surroundings of every place in the picture in which it was chosen."""

    def __init__(self, grey: np.ndarray, mask: np.ndarray, uv: np.ndarray) -> None:
        side = np.arange(-RADIUS, RADIUS + 1, STEP)
        spots = np.stack(np.meshgrid(side, side), -1).reshape(-1, 2).astype(np.float32)
        spots = spots[(spots**2).sum(1) <= (RADIUS + 0.5) ** 2]
        self.terms = _terms(spots)  # (K, 5)
        self.light = np.concatenate([np.ones((len(spots), 1)), spots / RADIUS], 1).astype(np.float32)  # (K, 3)
        at = uv[:, None].astype(np.float32) + spots
        self.look = _read(grey, at)  # (N, K)
        right, down = np.zeros_like(grey), np.zeros_like(grey)
        right[:, 1:-1], down[1:-1] = (grey[:, 2:] - grey[:, :-2]) / 2, (grey[2:] - grey[:-2]) / 2
        self.right, self.down = _read(right, at), _read(down, at)
        inside = cv2.erode(mask.astype(np.uint8), np.ones((3, 3))).astype(np.float32)
        soft = np.exp(-(spots**2).sum(1) / (2 * (0.6 * RADIUS) ** 2))
        self.weight = soft * (_read(inside, at) > 0.99)
        # (5,): what a bend does to the middle of a window
        self.middle = soft @ self.terms * [0, 0, 1, 1, 1] / soft.sum()

    def match(self, grey: np.ndarray, mask: np.ndarray, at: np.ndarray, lie: np.ndarray) -> tuple[np.ndarray, ...]:
        """From `at` (N, 2) to where the windows agree, by Gauss-Newton steps; how alike they are there, at most 1; and the
        shift in px, along the way in which a window holds least, that would make as much of a difference as is left."""
        at, lie, inside = at.astype(np.float32), lie.astype(np.float32), mask.astype(np.float32)
        spots, back = self.terms @ lie, np.linalg.inv(np.swapaxes(lie[:, :2], 1, 2))
        like, doubt, go = np.zeros(len(at), np.float32), np.full(len(at), np.inf, np.float32), np.arange(len(at))
        for _ in range(ROUNDS):
            on = at[go, None] + spots[go]
            weight = (self.weight[go] * (_read(inside, on) > 0.5)).astype(np.float32)
            look, new = (self._without_light(part, weight) for part in (self.look[go], _read(grey, on)))
            own, both, its = (_sum(weight, a, b) for a, b in ((look, look), (look, new), (new, new)))
            gain = np.clip(both / (own + 1e-6), 0.3, 3)[:, None]
            x, y = (
                gain * self._without_light(self.right[go] * back[go, :1, n] + self.down[go] * back[go, 1:, n], weight)
                for n in (0, 1)
            )
            rest = gain * look - new
            a, b, c = _sum(weight, x, x) + 1e-3, _sum(weight, x, y), _sum(weight, y, y) + 1e-3
            u, v = _sum(weight, x, rest), _sum(weight, y, rest)
            move = np.stack([c * u - b * v, a * v - b * u], 1) / (a * c - b * b)[:, None]
            length = np.linalg.norm(move, axis=1)
            at[go] += move * np.minimum(1, 1.5 / np.maximum(length, 1e-9))[:, None]
            enough = weight.sum(1) > np.maximum(0.5 * self.weight[go].sum(1), 1)
            like[go] = np.where(enough, both / np.sqrt(own * its + 1e-6), 0)
            least = (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b)
            doubt[go] = np.sqrt(_sum(weight, rest, rest) / np.maximum(least, 1e-6))
            go = go[length > 0.01]
            if not len(go):
                break
        return at.astype(float), like.astype(float), doubt.astype(float)

    def _without_light(self, part: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """What is left of (N, K) values in the windows when an even slope of light is taken out."""
        light = self.light
        square = (weight @ (light[:, :, None] * light[:, None]).reshape(len(light), 9)).reshape(-1, 3, 3)
        slope = np.linalg.solve(square + 1e-4 * np.eye(3, dtype=np.float32), ((weight * part) @ light)[..., None])
        return part - slope[..., 0] @ light.T


def _terms(spots: np.ndarray) -> np.ndarray:
    x, y = spots[..., 0], spots[..., 1]
    return np.stack([x, y, x * x / 2, x * y, y * y / 2], -1)


def _sum(weight: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (weight * a * b).sum(1)


def _read(picture: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(H, W) at places (..., 2) px, straight between the middles of the pixels; the border goes on outside."""
    height, width = picture.shape
    x, y = np.clip(at[..., 0] - 0.5, 0, width - 1.001), np.clip(at[..., 1] - 0.5, 0, height - 1.001)
    left, top = x.astype(np.int32), y.astype(np.int32)
    right, down = x - left, y - top
    flat, n = picture.ravel(), top * width + left
    upper = flat[n] * (1 - right) + flat[n + 1] * right
    return upper * (1 - down) + (flat[n + width] * (1 - right) + flat[n + width + 1] * right) * down
