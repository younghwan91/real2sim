"""The rules of the screen, fixed before the first judge saw a picture: what is shown, to whom, what is asked, and what an
answer counts for.

Ten fresh AI judges look at a few pairs of still pictures each: the recording of a take beside its simulation, cut the same way.
Over all judges a take is shown in 4 windows of the event x 5 crops. Two controls lie between these pairs. In a damaged pair the
recording stands beside itself, made a little worse the way a render goes wrong: whoever misses that cannot say that a render is
fine. In a real pair the recording stands beside a second take of the same event: what judges say when there is nothing to find.

A screen can fail a build or find nothing. It never passes one: a few judges and stills of one event are too little for that.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import linear_sum_assignment

JUDGES = 10
# Of the 20 damaged pairs. With fewer, the judges do not see well enough to say that nothing was found. A failure stands without it
# (decided on 28 December, after the first screen and not applied to it).
SIGHT_NEEDED = 17
BY_GUESSING = 0.01  # a count of right answers that guessing reaches less often than this fails the build

# The defaults of the modules, made for the domino clip; a recipe for another clip names its own.
WINDOWS = {  # the four clip frames of a sheet, in time order
    "standing": [10, 40, 70, 84],
    "tipping": [92, 98, 102, 105],
    "settling": [108, 113, 118, 124],
    "rest": [135, 165, 200, 235],
}
CROPS = {  # top left corner of a cut-out of half the picture's width and height, shown 1:1; [] is the whole picture at
    # half size. Every one of them shows simulated things: elsewhere the pixels are real on both sides.
    "yellow_red_pink": [200, 220],
    "green_blue_purple": [520, 220],
    "stick": [640, 130],
    "feet": [200, 360],
    "whole": [],
}
SIGHT = {  # damage -> the crops of its four pairs, all with the damaged things in view
    "sharpened": ["yellow_red_pink", "yellow_red_pink", "green_blue_purple", "green_blue_purple"],
    "saturated": ["yellow_red_pink", "green_blue_purple", "whole", "feet"],
    "smoothed": ["yellow_red_pink", "yellow_red_pink", "green_blue_purple", "green_blue_purple"],
    "weak_shadows": ["yellow_red_pink", "green_blue_purple", "feet", "feet"],
    "floating": ["yellow_red_pink", "green_blue_purple", "feet", "feet"],
}
LEVELS = {  # how strong each damage is
    "sharpened": 3.0,  # times the blocks' fine detail that is added once more
    "saturated": 1.2,  # factor on the saturation
    "smoothed": 1.2,  # px, of the blur that follows once the texture is gone
    "weak_shadows": 1.0,  # share of the shadow's depth that is taken away
    "floating": 3,  # px that the blocks stand too high
}
IN_WORDS = {  # for the report, which says beside each count how large the damage was
    "sharpened": "blocks with {:g} times their fine detail added once more, halos at the edges",
    "saturated": "colours {:g} times as strong",
    "smoothed": "blocks without texture and {:g} px soft",
    "weak_shadows": "{:.0%} of the shadow at the blocks' feet gone",
    "floating": "blocks {:g} px above their shadows",
}

QUESTION = """\
You are a blind judge in a small visual test. Use only the Read tool, and open only these {count} image files, in this order:
{files}
Do not open, list or search anything else, and run no commands: any other access voids the test.

Each image shows two versions of the same tabletop event, one left and one right of the vertical grey bar. Each version is a 2x2 \
set of frames from one fixed camera, in time order (top left, top right, bottom left, bottom right). One version was recorded \
by a real camera. The other is a physics simulation of that event, rendered by a computer. Decide which side is the \
simulation. Look at surfaces, edges, shadows, reflections, blur, colour and at how the objects touch. You must choose a side for \
every image, even when unsure. Judge every image on its own; the sides are random.

Answer with exactly {count} lines and nothing else, in this form:
<file name> | left or right | confidence 1 (guess), 2 (fairly sure) or 3 (certain) | the one thing that decided it, and on which \
object, at most 20 words
"""

Side = Literal["left", "right"]
Kind = Literal["test", "sight", "real", "parent", "matched"]


@dataclass(frozen=True)
class Card:
    """What a pair shows. test: real beside simulated; sight: real beside the same picture damaged; real: the two takes;
    parent: another project's own real beside its simulated; matched: ours again, at that pair's size and compression."""

    kind: Kind
    take: int  # 0 for a real pair, which shows both, and for a parent's
    window: str  # empty for a parent's pair
    crop: str  # for a parent's and a matched pair the name of the parent's
    damage: str = ""  # of a sight pair


@dataclass(frozen=True)
class Pair:
    """One picture for one judge. `side` is where the simulated, the damaged, or in a real pair the second take stands."""

    judge: int
    name: str  # of the file, without its ending
    kind: Kind
    take: int
    window: str
    crop: str
    damage: str
    side: Side


def deal(
    rendered: Sequence[int],
    windows: Mapping[str, Sequence[int]],
    crops: Mapping[str, Sequence[int]],
    sight: Mapping[str, Sequence[str]],
    seed: int,
    parents: Sequence[str] = (),
) -> list[Pair]:
    """Who sees what. `rendered`: the takes there is a simulation of; none makes a rehearsal with the controls alone.

    Every judge gets one real pair, one damaged pair of each take and two test pairs of each rendered take, and never the same
    take and window twice: a real picture that comes back in another pair gives its side away. Over all judges every window and
    crop of a rendered take is tested once.

    `parents` names ten pairs of another project. Every judge gets one of them, and one of ours at its size and compression. That
    one repeats a take and window of the judge's own test pairs: both sides come back there, which gives neither away.
    """
    if (len(windows), len(crops), [len(places) for places in sight.values()]) != (4, 5, [4] * 5):
        raise ValueError("the design needs 4 windows, 5 crops and 5 damages with 4 crops each")
    if parents and (len(set(parents)) != JUDGES or not rendered):
        raise ValueError(f"the comparison needs {JUDGES} different pairs of the parent and a render of ours")
    if any(place not in crops for places in sight.values() for place in places):
        raise ValueError("a damaged pair names an unknown crop")
    rng = np.random.default_rng(seed)
    judges = range(JUDGES)
    hands: list[list[Card]] = [[] for _ in judges]

    def seen(judge: int, crop: str) -> int:
        return sum(card.crop == crop for card in hands[judge])

    # Three judges see a real pair in each of two windows, two in each of the others; no window and crop comes twice.
    names, looks = _shuffled(rng, windows), _shuffled(rng, crops)
    places = [name for name, times in zip(names, (3, 3, 2, 2)) for _ in range(times)]
    real = dict(zip(_shuffled(rng, judges), places))
    for (judge, window), crop in zip(real.items(), looks * 2):
        hands[judge].append(Card("real", 0, window, crop))

    halves = {name: _shuffled(rng, places) for name, places in sight.items()}
    damage: dict[int, str] = {}
    for take in (1, 2):
        # One of the three windows left to a judge shows a damaged pair, the other two are for test pairs.
        left = [name for name in names for _ in range(5 - places.count(name))]
        window = _match(rng, judges, left, lambda judge, name: 99 * (name == real[judge]))
        kinds = [(name, crop) for name, four in halves.items() for crop in four[2 * take - 2 : 2 * take]]
        kind = _match(rng, judges, kinds, lambda j, it: 99 * (it[0] == damage.get(j)) + seen(j, it[1]))
        damage.update({judge: kind[judge][0] for judge in judges})
        for judge in judges:
            hands[judge].append(Card("sight", take, window[judge], kind[judge][1], damage[judge]))
        for name in windows if take in rendered else ():
            free = [judge for judge in judges if name not in (real[judge], window[judge])]
            for judge, crop in _match(rng, free, list(crops), seen).items():
                hands[judge].append(Card("test", take, name, crop))

    if parents:
        cells = [(take, name) for take in rendered for name in names] * (2 if len(rendered) == 2 else 3)
        tested = [{(card.take, card.window) for card in hand if card.kind == "test"} for hand in hands]
        ours = _match(rng, judges, cells, lambda judge, cell: 99 * (cell not in tested[judge]))
        for judge, name in zip(judges, _shuffled(rng, parents)):
            hands[judge] += [Card("parent", 0, "", name), Card("matched", *ours[judge], name)]

    files = _names(rng, sum(map(len, hands)))
    return [
        Pair(judge + 1, files.pop(), *dataclasses.astuple(card), side="left" if rng.random() < 0.5 else "right")
        for judge in judges
        for card in _shuffled(rng, hands[judge])
    ]


def _shuffled(rng: np.random.Generator, items: Iterable) -> list:
    items = list(items)
    return [items[i] for i in rng.permutation(len(items))]


def _match(rng: np.random.Generator, rows: Sequence[int], columns: list, objection: Callable) -> dict[int, Any]:
    """Each row gets a column of its own, with the fewest objections in all, by lot among equals."""
    lot = rng.random((len(rows), len(columns))) / (2 * len(rows))
    cost = lot + [[objection(row, column) for column in columns] for row in rows]
    return {rows[i]: columns[j] for i, j in zip(*linear_sum_assignment(cost))}


def _names(rng: np.random.Generator, count: int) -> list[str]:
    """Different names that spell nothing."""
    letters, made = list("bcdfghjkmnpqrstvwxz"), set()
    while len(made) < count:
        made.add("".join(rng.choice(letters, 5)))
    return _shuffled(rng, sorted(made))


def seal(lines: Iterable[str]) -> str:
    """The sha256 that shows later that the key is still the one the pictures were made with."""
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def limits(count: int) -> tuple[int, int]:
    """(low, high): at `high` or more right answers of `count`, or at `low` or fewer, the two sides can be told apart."""
    tail = 0.0
    for right in range(count, -1, -1):
        tail += math.comb(count, right) / 2**count
        if tail >= BY_GUESSING:
            return count - right - 1, right + 1
    raise ValueError("no pairs")
