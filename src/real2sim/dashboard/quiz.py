"""Which one is real? A round is ten pairs of one scene, each a still or a short piece that shows both sides at the same moment. Which side
is above is drawn by lot for every pair, and nothing that leaves here says it before the last answer is in: told after each pair, the first
answers would teach the eye what to look for in the others.

Rounds live in memory. No statistics are made of them: whoever has found a mark of the simulation finds it ten times.
"""

from __future__ import annotations

import random
import secrets
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..contract import Clip, Frames
from . import Trouble, media, scenes

PAIRS, STILLS, PIECE_S = 10, 5, 1.2  # s as it is played
LEAST = 2 * PAIRS  # pictures of a film, or its moments are not ten different ones
FROM_EVENT = 5  # of the ten pairs; the others show the time before and after it
ROUNDS = 50  # that are remembered

Half = Literal["first", "second"]  # the upper one, the lower one


@dataclass(frozen=True)
class Pair:
    """The drawn pictures `first` to `last`; one is a still. `real`: the half with the film in it."""

    first: int
    last: int
    real: Half

    @property
    def middle(self) -> int:
        return (self.first + self.last + 1) // 2


@dataclass
class Round:
    clip: Clip
    frames: Frames
    pairs: list[Pair]
    said: dict[int, Half] = field(default_factory=dict)


_rounds: OrderedDict[str, Round] = OrderedDict()


def begin(runs: Path, body: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(body.get("scene", ""))
    scene, its = scenes.described(runs, scene_id), scenes.parts(runs, scene_id)
    if scene["drawn"]:
        raise Trouble(
            409,
            "nobody_filmed_it",
            "Nobody filmed this scene: both sides are drawn.",
            "아무도 찍지 않은 장면입니다. 양쪽 모두 그린 것입니다.",
        )
    if scene["film"]["frames"] < LEAST:
        raise Trouble(
            409,
            "too_short",
            "This video is too short for ten different moments.",
            "영상이 짧아서 서로 다른 순간을 열 개 고를 수 없습니다.",
        )
    clip, frames = Clip.load(its["clip"]), Frames.load(its["frames"])
    fps, plays = float(media.rate(frames.t)), float(media.plays(frames.t))
    times = [round((moment["t"] - frames.t[0]) * fps) for moment in scene["moments"]]
    event = (times[0], times[-1]) if times else None
    pairs = deal(len(frames.t), event, round(PIECE_S * plays), random.SystemRandom())
    name = secrets.token_urlsafe(9)
    _rounds[name] = Round(clip, frames, pairs)
    while len(_rounds) > ROUNDS:
        _rounds.popitem(last=False)
    return {"id": name, "pairs": [_told(pair) | {"fps": fps, "plays": plays} for pair in pairs]}


def _told(pair: Pair) -> dict[str, Any]:
    still = pair.first == pair.last
    return {"kind": "still" if still else "piece", "frames": pair.last - pair.first + 1}


def deal(count: int, event: tuple[int, int] | None, length: int, draw: random.Random) -> list[Pair]:
    """Ten different moments among `count` pictures, half of them from the event. A piece has at most `length` pictures."""
    half = min(length, count // 2) // 2
    inside = range(event[0], event[1] + 1) if event else ()
    outside = [n for n in range(count) if n not in inside]
    pieces = _moments(range(half, count - half), inside, outside, PAIRS - STILLS, FROM_EVENT - STILLS // 2, draw)
    left = [n for n in range(count) if n not in pieces]
    stills = _moments(left, inside, outside, STILLS, STILLS // 2, draw)
    spans = [(n - half, n + half - 1) for n in pieces] + [(n, n) for n in stills]
    draw.shuffle(spans)
    still = draw.choice([k for k, (first, last) in enumerate(spans) if first == last])
    spans.insert(
        0, spans.pop(still)
    )  # is there at once; a piece has to be made first, and who presses meanwhile presses in vain
    return [Pair(first, last, draw.choice(("first", "second"))) for first, last in spans]


def _moments(
    free: Collection[int],
    inside: Collection[int],
    outside: Collection[int],
    many: int,
    from_inside: int,
    draw: random.Random,
) -> list[int]:
    """So many of the free ones, spread over the time inside the event and outside of it; where one of the two is too short, over all."""
    parts = [
        ([n for n in free if n in where], some)
        for where, some in ((inside, from_inside), (outside, many - from_inside))
    ]
    if any(len(there) < some for there, some in parts):
        parts = [(list(free), many)]
    return [int(draw.choice(run)) for there, some in parts for run in np.array_split(there, some)]


def picture(name: str, number: int) -> Path:
    its = _round(name, number)
    pair = its.pairs[number]
    return media.piece(its.clip, its.frames, pair.first, pair.last, pair.real == "first")


def answered(name: str, number: int, body: dict[str, Any]) -> dict[str, Any]:
    """How many answers are missing; with the last one, the truth about all of them."""
    its = _round(name, number)
    if body.get("real") not in ("first", "second"):
        raise Trouble(400, "not_understood", "The request could not be read.", "요청을 읽지 못했습니다.")
    if len(its.said) == PAIRS and its.said[number] != body["real"]:  # the same once more: the truth did not arrive
        raise Trouble(409, "all_answered", "All ten are answered.", "열 개 모두 답했습니다.")
    its.said[number] = body["real"]
    left = PAIRS - len(its.said)
    return {"left": left} if left else {"left": 0, "answers": [_truth(its, n) for n in range(PAIRS)]}


def _truth(its: Round, number: int) -> dict[str, Any]:
    pair = its.pairs[number]
    return {"said": its.said[number], "real": pair.real, "t": float(its.frames.t[pair.middle])}


def _round(name: str, number: int) -> Round:
    if name not in _rounds or not 0 <= number < PAIRS:
        raise Trouble(404, "no_such_round", "This round is over. Start a new one.", "끝난 회차입니다. 새로 시작하세요.")
    return _rounds[name]
