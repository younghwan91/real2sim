"""Two minutes for a human viewer: ten numbered pairs of moving pictures, eight with a simulated side and two with a damaged one.

Somebody who knows the clip sees them before any video that says which side is which, answers with ten letters, L or R, and says
what gave it away.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence

import cv2
import numpy as np

from .picture import cut
from .protocol import Pair

FIRST, LAST = 80, 130  # clip frames: from just before the first contact until almost everything lies still
VIEWS = {  # as `protocol.CROPS`; two rendered takes are shown in the first four, a single one in the first eight
    "whole": [],
    "left_blocks": [200, 220],
    "right_blocks": [520, 220],
    "stick": [640, 130],
    "feet": [200, 360],
    "middle": [360, 200],
    "tops": [200, 130],
    "right_feet": [520, 360],
    "between": [300, 260],
    "middle_feet": [360, 330],
}
# What the judges catch most reliably, because a miss costs the viewer a second viewing. In views that no test pair has: the picture that
# comes back would be the recording.
DAMAGED = {"smoothed": "between", "floating": "middle_feet"}
TESTS = 8
CAN_TELL = 7  # right answers of the eight; guessing gets there in 3.5 % of cases

CANVAS = (1920, 1080)
GREY = 128


def plan(
    rendered: Sequence[int], views: Mapping[str, Sequence[int]], damaged: Mapping[str, str], seed: int
) -> list[Pair]:
    rng = np.random.default_rng(seed)
    looks = list(views)[: TESTS // len(rendered)]
    cards = [("test", take, view, "") for take in rendered for view in looks]
    cards += [("sight", take, view, name) for take, (name, view) in zip([*rendered, *rendered], damaged.items())]
    if len({(take, view) for _, take, view, _ in cards}) < len(cards):
        raise ValueError("a damaged pair repeats the take and view of another pair")
    if len(cards) != TESTS + 2:
        raise ValueError(f"two minutes are {TESTS} test pairs and 2 damaged ones, not {len(cards)} pairs")
    sides = np.where(rng.random(len(cards)) < 0.5, "left", "right").tolist()
    order = [cards[i] for i in rng.permutation(len(cards))]
    return [
        Pair(0, str(number), kind, take, "fall", view, damage, side)
        for number, ((kind, take, view, damage), side) in enumerate(zip(order, sides), 1)
    ]


def pane(frame: np.ndarray, corner: Sequence[int]) -> np.ndarray:
    """What one side shows: the same cut-outs as in the still pictures, enlarged until two of them fill the canvas."""
    picture = cut(frame, corner) if corner else frame
    height, width = picture.shape[:2]
    scale = min((CANVAS[0] // 2 - 16) / width, 0.75 * CANVAS[1] / height)
    size = 2 * round(width * scale / 2), 2 * round(height * scale / 2)
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def film(pairs: Iterable[Sequence[Sequence[np.ndarray]]], fps: float) -> Iterator[np.ndarray]:
    """`pairs`: the pictures of the left and of the right side. Each pair runs three times at the clip's own speed, its last picture
    stays for 2 s, then come 4 s of grey to write the answer down."""
    for number, sides in enumerate(pairs, 1):
        shown = [_canvas(number, *panes) for panes in zip(*sides, strict=True)]
        for _ in range(3):
            yield from shown
        yield from [shown[-1]] * round(2 * fps)
        yield from [_canvas(number)] * round(4 * fps)


def _canvas(number: int, *panes: np.ndarray) -> np.ndarray:
    picture = np.full((CANVAS[1], CANVAS[0], 3), GREY, np.uint8)
    middle, letter = CANVAS[0] // 2, CANVAS[1] / 1080  # of one unit of text size
    for center, name, pane in zip((middle // 2, middle + middle // 2), "LR", panes):
        height, width = pane.shape[:2]
        x, y = (center - width // 2) // 2 * 2, (CANVAS[1] - height) // 3 * 2  # even: both sides meet the encoder alike
        picture[y : y + height, x : x + width] = pane
        _write(picture, name, center, y - round(24 * letter), 1.6 * letter)
    if panes:
        _write(picture, str(number), middle, round(96 * letter), 3 * letter)
    else:
        _write(picture, f"{number}:  L  or  R ?", middle, CANVAS[1] // 2, 3 * letter)
    return picture


def _write(picture: np.ndarray, text: str, center: int, bottom: int, size: float) -> None:
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(1.4 * size))
    width = cv2.getTextSize(text, font, size, thick)[0][0]
    cv2.putText(picture, text, (center - width // 2, bottom), font, size, (20, 20, 20), thick, cv2.LINE_AA)


def verdict(pairs: Sequence[Pair], letters: str) -> str:
    """What the viewer's ten letters say."""
    sides = [{"L": "left", "R": "right"}[letter] for letter in letters.upper() if letter in "LRlr"]
    if len(sides) != len(pairs):
        raise ValueError(f"{len(pairs)} letters are needed, L or R, not {len(sides)}")
    right = {pair.name for pair, side in zip(pairs, sides) if pair.side == side}
    missed = [pair for pair in pairs if pair.kind == "sight" and pair.name not in right]
    if missed:
        names = ", ".join(f"{pair.name} ({pair.damage})" for pair in missed)
        return f"Damaged pair {names} was missed: nothing is read. Repeat on a larger picture."
    count = sum(pair.name in right for pair in pairs if pair.kind == "test")
    if count >= CAN_TELL:
        return f"{count} of {TESTS}: the viewer can tell which side is the simulation."
    return f"{count} of {TESTS}: not shown this time that the viewer can tell. That is not a pass."
