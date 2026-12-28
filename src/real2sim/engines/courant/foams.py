"""Soft foam in the engine's own cards.

The engine's reader computes the solids of `*MAT_LOW_DENSITY_FOAM` with its element 18, and that one is lost when the foam is pressed hard. Twelve
uneven blocks, 80 mm high, half of them pushed aside as well, were pressed flat at 15 m/s: with 18 all twelve ended in values that are no numbers
between 41 and 47 mm, and neither a fifth of the step nor double precision helps. The radiator of a car did the same 50 ms after the touch. The
engine's plain full element, 17, with strains against the beginning, brought ten of the twelve to 78 mm and lost the others at 63 and 76; until 18
breaks, both take the same work to 0.1 %. What the deck asks for, ELFORM 2, is a full element too.

The reader also gives such solids a numerical viscosity of 0.05. It is left out: with it nine of the twelve broke between 50 and 65 mm, and the work
changed by less than 1 % from a quarter of the height on.
"""

from __future__ import annotations

import numpy as np

from ...contract import Refused
from . import cards as lsdyna
from . import native
from .cards import Card, Part

LAW = "*MAT_LOW_DENSITY_FOAM"
FULL, AGAINST_THE_BEGINNING = 17, 10  # the engine's element, and how it measures strain
READING = f"soft foam as Isolid {FULL}, Ismstr {AGAINST_THE_BEGINNING}"


def of(parts: dict[int, tuple[str, int, int]], given: list[Card], solids: np.ndarray) -> list[Part]:
    return lsdyna.made_of(parts, given, solids, (LAW,))


def cards(foams: list[Part], model: list[Card], solids: np.ndarray) -> str:
    """Parts, sections, laws and elements. The curves stay with the makers."""
    sections, laws = lsdyna.numbered(model, "*SECTION_SOLID"), lsdyna.numbered(model, LAW)
    text = ""
    for foam in foams:
        form = lsdyna.ints(sections[foam.section].lines[0])[1]
        if form != 2:
            raise Refused("unknown_foam", f"part {foam.number} has solids of type {form}")
        text += native.part(foam.number, foam.title, foam.section, foam.material)
        text += native.solid(foam.section, foam.title, FULL, AGAINST_THE_BEGINNING)
        text += _law(foam, laws[foam.material])
        text += native.solids(foam.number, np.delete(solids[solids[:, 1] == foam.number], 1, axis=1).tolist())
    return text


def _law(foam: Part, card: Card) -> str:
    _, density, young, curve, cut, unloading, *others = (lsdyna.number(card.lines[0], k) for k in range(7))
    shape, *more, stiffest, _ = (lsdyna.number(card.lines[1], k) for k in range(7))
    if any([*others, *more]):
        raise Refused("unknown_foam", f"part {foam.number} has foam that fails, or minds how fast it is pressed")
    return native.foam(foam.material, foam.title, density, young, stiffest, cut or 1e20, shape or 1.0, unloading or 1.0, int(curve))  # fmt: skip
