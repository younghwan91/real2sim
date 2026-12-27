"""Regions of even colour in one picture: small cells, joined where the picture hardly changes across their common border."""

from __future__ import annotations

import heapq

import cv2
import numpy as np

STEP = 8  # px between the seeds of the cells
CONTRAST = 9.0  # CIELAB units; a weaker border is no border


def regions(picture: np.ndarray, split: np.ndarray) -> np.ndarray:
    """(H, W) labels 0..n-1 of (H, W, 3) uint8. No region reaches across the border of the mask `split`."""
    parts = np.unique(_cells(picture) * 2 + split, return_inverse=True)[1].reshape(split.shape)
    return _joined(picture, parts)


def lab(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((picture / 255).astype(np.float32), cv2.COLOR_RGB2LAB)


def _cells(picture: np.ndarray) -> np.ndarray:
    """Watershed from a grid of seeds, each moved to the flattest place nearby."""
    height, width = picture.shape[:2]
    smooth = cv2.medianBlur(picture, 3)
    slope = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(-1)
    label = np.zeros((height, width), np.int32)
    seeds = [(y, x) for y in range(STEP // 2, height, STEP) for x in range(STEP // 2, width, STEP)]
    for number, (y, x) in enumerate(seeds, 1):
        top, left = y - 2, x - 2
        around = slope[top : y + 3, left : x + 3]
        row, col = np.unravel_index(around.argmin(), around.shape)
        label[top + row, left + col] = number
    cv2.watershed(smooth, label)
    lines = label <= 0  # the watershed leaves lines between the cells: give them to a neighbour
    label[lines] = 0
    label[lines] = cv2.dilate(label.astype(np.float32), np.ones((3, 3), np.uint8))[lines].astype(np.int32)
    return np.maximum(label, 1)


def _joined(picture: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Neighbours become one region, the weakest border first, until every border left has more than CONTRAST."""
    count = int(label.max()) + 1
    borders: list[dict[int, tuple[float, int]]] = [{} for _ in range(count)]  # neighbour -> (sum, number of samples)
    for low, high, total, length in _borders(lab(cv2.medianBlur(picture, 3)), label, count):
        borders[low][high] = borders[high][low] = (total, length)
    parent = np.arange(count)
    queue = [(s / n, i, j, n) for i in range(count) for j, (s, n) in borders[i].items() if i < j]
    heapq.heapify(queue)
    while queue:
        contrast, keep, gone, length = heapq.heappop(queue)
        if contrast > CONTRAST:
            break
        if borders[keep].get(gone, (0.0, 0))[1] != length:
            continue  # one of the two has grown meanwhile
        parent[gone] = keep
        del borders[keep][gone]
        for other, (total, length) in borders[gone].items():
            if other != keep:
                before = borders[keep].get(other, (0.0, 0))
                now = (total + before[0], length + before[1])
                del borders[other][gone]
                borders[keep][other] = borders[other][keep] = now
                heapq.heappush(queue, (now[0] / now[1], keep, other, now[1]))
        borders[gone] = {}
    while (parent[parent] != parent).any():
        parent = parent[parent]
    return np.unique(parent[label], return_inverse=True)[1].reshape(label.shape)


def _borders(colour: np.ndarray, label: np.ndarray, count: int, reach: int = 2):
    """For each pair of neighbours: both labels, the sum of the colour steps across their border, how many steps."""
    height, width = label.shape
    pairs, steps = [], []
    for down, right in ((0, 1), (1, 0)):
        a, b = label[: height - down, : width - right], label[down:, right:]
        y, x = np.nonzero(a != b)
        before = np.maximum(y - reach * down, 0), np.maximum(x - reach * right, 0)
        behind = np.minimum(y + (1 + reach) * down, height - 1), np.minimum(x + (1 + reach) * right, width - 1)
        steps.append(np.linalg.norm(colour[before] - colour[behind], axis=-1))
        low, high = np.minimum(a[y, x], b[y, x]), np.maximum(a[y, x], b[y, x])
        pairs.append(low.astype(np.int64) * count + high)
    pair, where = np.unique(np.concatenate(pairs), return_inverse=True)
    total, length = np.bincount(where, np.concatenate(steps)), np.bincount(where)
    return zip((pair // count).tolist(), (pair % count).tolist(), total.tolist(), length.tolist())
