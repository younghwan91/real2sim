"""One picture that shows an agent what was found: frame numbers, a pixel grid, and an outline around every thing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

WIDTH = 1280  # px of the sheet; an agent sees a larger picture only shrunk
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Tile:
    frame: int
    title: str
    marks: Mapping[str, np.ndarray]  # name -> mask on the picture or on a smaller one of the same shape
    doubts: Mapping[str, np.ndarray]  # what was left out, drawn thinner


def draw(frames: np.ndarray, tiles: list[Tile]) -> np.ndarray:
    """The first tile in full width, the others below it, two in a row."""
    large, *rest = [_tile(frames[tile.frame], tile, WIDTH if i == 0 else WIDTH // 2) for i, tile in enumerate(tiles)]
    rows = [large]
    for left, right in zip(rest[::2], [*rest[1::2], *([np.zeros_like(rest[-1])] if len(rest) % 2 else [])]):
        rows.append(np.concatenate([left, right], 1))
    return np.concatenate(rows)


def _tile(picture: np.ndarray, tile: Tile, width: int) -> np.ndarray:
    scale = width / picture.shape[1]
    size = width, 2 * round(picture.shape[0] * scale / 2)
    image = cv2.resize(picture, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    _grid(image, scale)
    for name, mask in tile.doubts.items():
        _outline(image, mask, name, (190, 190, 190), 1)
    for name, mask in tile.marks.items():
        _outline(image, mask, name, (255, 0, 255), 2)
    _text(image, f"frame {tile.frame}: {tile.title}", (8, 22), 0.6)
    return image


def _grid(image: np.ndarray, scale: float) -> None:
    """Ticks every 100 px of the working grid along the bottom and the left, with numbers every 200."""
    height, width = image.shape[:2]
    for value in range(100, round(width / scale), 100):
        x = round(value * scale)
        _tick(image, (x, height - 1), (x, height - 9))
        if value % 200 == 0:
            _text(image, str(value), (x - 14, height - 12), 0.4)
    for value in range(100, round(height / scale), 100):
        y = round(value * scale)
        _tick(image, (0, y), (8, y))
        if value % 200 == 0:
            _text(image, str(value), (11, y + 4), 0.4)


def _tick(image: np.ndarray, start: tuple[int, int], end: tuple[int, int]) -> None:
    cv2.line(image, start, end, (0, 0, 0), 3)
    cv2.line(image, start, end, (255, 255, 255), 1)


def _outline(image: np.ndarray, mask: np.ndarray, name: str, color: tuple[int, int, int], thick: int) -> None:
    mask = cv2.resize(mask.astype(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, lines, -1, color, thick, cv2.LINE_AA)
    x, y, _, height = cv2.boundingRect(mask)
    _text(image, name, (x, y - 6 if y > 40 else y + height + 14), 0.45)


def _text(image: np.ndarray, text: str, at: tuple[int, int], size: float) -> None:
    (width, height), below = cv2.getTextSize(text, FONT, size, 1)
    x, y = max(0, min(at[0], image.shape[1] - width - 2)), max(height + 2, min(at[1], image.shape[0] - below))
    cv2.rectangle(image, (x - 2, y - height - 3), (x + width + 2, y + below), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), FONT, size, (255, 255, 255), 1, cv2.LINE_AA)
