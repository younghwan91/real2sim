"""Where to point the segmenter, found without a person.

An object whose label names a colour ("purple wooden block") is the largest blob of that colour in the first frame. A
driver is what changes the picture before anything else moves. Where that cannot tell, the module refuses and asks for a
`prompt` in the recipe, which wins over both: `prompt = {frame = 0, box = [x0, y0, x1, y1]}` or `{frame = 0, point = [x, y]}`,
in pixels of the working grid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..contract import Refused

# Colour word -> hue in degrees and how far it may be off, the lowest and highest saturation (0..1), the lowest value.
COLORS = {
    "red": (8, 14, 0.65, 1.0, 40),
    "orange": (28, 10, 0.45, 1.0, 200),  # wood has this hue too, but is darker
    "yellow": (47, 14, 0.65, 1.0, 40),
    "green": (125, 45, 0.35, 1.0, 40),
    "blue": (210, 32, 0.4, 1.0, 40),
    "purple": (282, 34, 0.25, 1.0, 40),
    "violet": (282, 34, 0.25, 1.0, 40),
    "pink": (355, 28, 0.25, 0.62, 40),
}
PLAIN = ("black", "white", "grey", "gray", "brown")  # no hue of their own: they show by being darker or lighter
MOVED = 25  # grey levels; a clear change, above noise and soft shadows
CHANGED = 9  # grey levels; above the noise of a compressed video


@dataclass(frozen=True)
class Prompt:
    """What is known about one object in one frame, in pixels of the working grid."""

    frame: int
    box: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1
    points: tuple[tuple[float, float], ...] = ()  # x, y: on the object
    # (H, W) bool: places that look different before or after. With it a point only may lie on the object: what the
    # segmenter finds there counts when it changed as a whole. A shadow lies on something larger that did not.
    changed: np.ndarray | None = None


def find(frames: np.ndarray, objects: list[dict[str, Any]]) -> dict[str, list[Prompt]]:
    """Prompts for every object of the recipe's list; of several, the one that shows most of the object is to be used.

    `frames` is (F, H, W, 3) uint8 from a camera that stands still.
    """
    scale = min(frames.shape[1:3]) / 720  # sizes in pixels below are meant for a picture of 720 rows
    prompts = {thing["id"]: [_written(thing, len(frames))] for thing in objects if "prompt" in thing}
    others = [thing for thing in objects if thing["role"] != "driver"]
    written = [_around(prompts[thing["id"]][0], frames) for thing in others if "prompt" in thing]
    blobs = _color_blobs(frames[0], others, scale)
    prompts |= {name: [Prompt(0, _box(blob), _spread(blob, scale, most=1))] for name, blob in blobs.items()}
    drivers = [thing["id"] for thing in objects if thing["role"] == "driver" and "prompt" not in thing]
    if len(drivers) > 1:
        raise Refused("no_prompt", f"motion cannot tell {drivers} apart: write a prompt for each in the recipe")
    for name in drivers:
        prompts[name] = _driver(frames, [*blobs.values(), *written], name, scale)
    return prompts


def _written(thing: dict[str, Any], count: int) -> Prompt:
    given = thing["prompt"]
    if not set(given) <= {"frame", "box", "point"} or not {"box", "point"} & set(given):
        raise ValueError(f"{thing['id']}: a prompt has a box or a point, and a frame; not {given}")
    frame = given.get("frame", 0)
    if not 0 <= frame < count:
        raise ValueError(f"{thing['id']}: there is no frame {frame}, the clip has {count}")
    return Prompt(
        frame, tuple(given["box"]) if "box" in given else None, (tuple(given["point"]),) if "point" in given else ()
    )


def _around(prompt: Prompt, frames: np.ndarray) -> np.ndarray:
    """Pixels (H, W) where a written prompt says that its object is: the box, or what has the colour of the point."""
    height, width = frames.shape[1:3]
    here = np.zeros((height + 2, width + 2), np.uint8)  # OpenCV wants a rim of one pixel
    if prompt.box:
        x0, y0, x1, y1 = (max(round(v), 0) for v in prompt.box)
        here[1:-1, 1:-1][y0:y1, x0:x1] = 1
    else:
        x, y = prompt.points[0]
        how = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY
        cv2.floodFill(frames[prompt.frame].copy(), here, (int(x), int(y)), 0, (MOVED,) * 3, (MOVED,) * 3, how)
    return here[1:-1, 1:-1] > 0


def color_mask(image: np.ndarray, word: str) -> np.ndarray:
    """Pixels that fit a colour word: by hue and saturation, or for a plain colour by brightness against what is around."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV_FULL)
    hue, saturation, value = hsv[..., 0] * (360 / 256), hsv[..., 1] / 255, hsv[..., 2]
    if word not in PLAIN:
        middle, width, low, high, dark = COLORS[word]
        off = np.abs((hue - middle + 180) % 360 - 180)
        return (off <= width) & (saturation >= low) & (saturation <= high) & (value > dark)
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1
    contrast = grey / cv2.GaussianBlur(grey, (0, 0), min(image.shape[:2]) / 12)
    if word == "black":
        return (value < 70) & (contrast < 0.6)
    if word == "white":
        return (value > 150) & (saturation < 0.25) & (contrast > 1.2)
    if word == "brown":
        return (np.abs(hue - 20) <= 15) & (saturation > 0.35) & (value > 40) & (value < 130) & (contrast < 0.7)
    return (value > 40) & (value < 200) & (saturation < 0.2) & (np.abs(np.log(contrast)) > 0.2)


def color_word(label: str) -> str | None:
    return next((word for word in re.findall(r"[a-z]+", label.lower()) if word in COLORS or word in PLAIN), None)


def _color_blobs(image: np.ndarray, things: list[dict[str, Any]], scale: float) -> dict[str, np.ndarray]:
    """The blob of every object without a prompt, by the colour in its label; no two objects may mean the same one."""
    blobs: dict[str, np.ndarray] = {}
    words = {thing["id"]: color_word(thing["label"]) for thing in things}
    for thing in things:
        if "prompt" in thing:
            continue
        name, word = thing["id"], words[thing["id"]]
        if word is None:
            raise Refused("no_prompt", f"{name}: {thing['label']!r} names no colour, so write a prompt in the recipe")
        same = [other for other in words if words[other] == word]
        if len(same) > 1:
            raise Refused("same_colour", f"{', '.join(same)} are all {word}: write a prompt for each in the recipe")
        mask = _opened(color_mask(image, word), scale)
        blob = largest(mask)
        if blob.sum() < 100 * scale**2:
            raise Refused(
                "object_not_found", f"{name}: nothing {word} in the first frame; write a prompt in the recipe"
            )
        if word in PLAIN and largest(mask & ~blob).sum() > 0.05 * blob.sum():
            raise Refused("no_prompt", f"{name}: more than one thing looks {word}; write a prompt in the recipe")
        for other, taken in blobs.items():
            if (blob & taken).any():
                raise Refused(
                    "same_colour", f"{other}, {name} are the same blob: write a prompt for each in the recipe"
                )
        blobs[name] = blob
    return blobs


def _first_motion(frames: np.ndarray, blobs: list[np.ndarray]) -> int:
    """The last frame in which all blobs still show what they showed in the first one.

    A pixel may show what its neighbours showed: a camera that slides by half a pixel moves no object.
    """
    if not blobs:
        return len(frames) - 1
    rows, cols = np.nonzero(np.any(blobs, axis=0))
    near = np.ones((3, 3), np.uint8)
    low = cv2.erode(frames[0], near)[rows, cols].astype(np.int16) - MOVED
    high = cv2.dilate(frames[0], near)[rows, cols].astype(np.int16) + MOVED
    for i in range(1, len(frames)):
        now = frames[i][rows, cols]
        changed = ((now < low) | (now > high)).any(-1)
        if changed.sum() > 0.002 * len(rows):
            return max(i - 2, 0)
    return len(frames) - 1


def _driver(frames: np.ndarray, blobs: list[np.ndarray], name: str, scale: float) -> list[Prompt]:
    """What moves before any other object does, in the frames where most of it shows and it does not touch the border.

    Only frames before the first contact are used, so a clip that ends there gives the same answer as the whole one.
    """
    picks = np.unique(np.linspace(0, _first_motion(frames, blobs), 25).astype(int))
    early = np.stack([frames[i] for i in picks]).astype(np.int16)
    usual = np.median(early, axis=0).astype(np.int16)
    rim = 2 * round(4 * scale) + 1
    others = np.any([*blobs, np.zeros(usual.shape[:2], bool)], axis=0).astype(np.uint8)
    others = cv2.dilate(others, np.ones((rim, rim), np.uint8)) > 0
    shapes = [_opened(np.abs(frame - usual).max(-1) > CHANGED, scale) & ~others for frame in early]
    sizes = np.array([shape.sum() for shape in shapes])
    if sizes.max() < 200 * scale**2:
        raise Refused("no_prompt", f"{name}: nothing moves before the other objects do; write a prompt in the recipe")
    whole = [not (s[0].any() or s[-1].any() or s[:, 0].any() or s[:, -1].any()) for s in shapes]
    prompts = []
    for i in np.argsort(-sizes * np.where(whole, 1.0, 0.5), kind="stable")[:5]:
        changed = np.max([np.abs(other - early[i]).max(-1) for other in early], axis=0) > CHANGED
        prompts.append(Prompt(int(picks[i]), None, _spread(shapes[i], scale), _opened(changed, scale) & ~others))
    return prompts


def _spread(mask: np.ndarray, scale: float, most: int = 20) -> tuple[tuple[float, float], ...]:
    """Places deep inside a mask, the deepest first, some way apart."""
    left, places = mask.copy().astype(np.uint8), []
    while len(places) < most and left.any():
        depth = cv2.distanceTransform(np.pad(left, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        row, col = np.unravel_index(depth.argmax(), depth.shape)
        if depth[row, col] < 3 * scale:
            break
        places.append((float(col) + 0.5, float(row) + 0.5))
        cv2.circle(left, (int(col), int(row)), round(12 * scale), 0, -1)
    return tuple(places)


def largest(mask: np.ndarray) -> np.ndarray:
    count, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return parts == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if count > 1 else np.zeros(mask.shape, bool)


def _opened(mask: np.ndarray, scale: float) -> np.ndarray:
    """Without specks and thin lines."""
    side = 2 * round(2 * scale) + 1
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((side, side), np.uint8)) > 0


def _box(blob: np.ndarray) -> tuple[float, float, float, float]:
    x, y, w, h = cv2.boundingRect(blob.astype(np.uint8))
    return float(x), float(y), float(x + w), float(y + h)
