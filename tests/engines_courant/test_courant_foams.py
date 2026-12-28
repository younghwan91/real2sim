"""Soft foam in the engine's own cards, against what the makers' cards ask for."""

import numpy as np
import pytest

from real2sim.contract import Refused
from real2sim.engines.courant import cards, foams, native
from real2sim.engines.courant.cards import Card, number

SOLIDS = np.array([[5, 9, 1, 2, 3, 4, 5, 6, 7, 8], [6, 8, 5, 6, 7, 8, 9, 10, 11, 12]])
PARTS = {9: ("cooler", 90, 900), 8: ("bolt", 80, 800)}


def model(form: int = 2, rates: float = 0.0) -> list[Card]:
    foam = f"{900:10d}{7.7e-10:10.3e}{21.0:10.1f}{33:10d}{15.0:10.1f}{'':10}{rates:10.1f}"
    return [
        Card("*PART", ["cooler", f"{9:10d}{90:10d}{900:10d}", "bolt", f"{8:10d}{80:10d}{800:10d}"]),
        Card("*SECTION_SOLID", [f"{90:10d}{form:10d}"]), Card("*SECTION_SOLID", [f"{80:10d}{2:10d}"]),
        Card("*MAT_LOW_DENSITY_FOAM", [foam, f"{'':50}{20000.0:10.1f}"]), Card("*MAT_ELASTIC", [f"{800:10d}"]),
        Card("*ELEMENT_SOLID", ["".join(f"{value:8d}" for value in row) for row in SOLIDS.tolist()]),
    ]  # fmt: skip


def written(given: list[Card]) -> dict[str, list[str]]:
    """The lines under each keyword of the engine, without the titles."""
    blocks = foams.cards(foams.of(PARTS, given, SOLIDS), given, SOLIDS).split("\n/")
    return {"/" + first.lstrip("/"): rest for first, *rest in (block.strip("\n").split("\n") for block in blocks)}


def test_soft_foam_gets_the_plain_full_element_and_the_law_of_its_deck():
    text = written(model())
    assert list(text) == ["/PART/9", "/PROP/SOLID/90", "/MAT/LAW90/900", "/BRICK/9"]
    _, flags, viscous, *_ = text["/PROP/SOLID/90"]
    assert [int(flags[:10]), int(flags[10:20])] == [17, 10] and not viscous.strip(" 0")
    _, density, stiff, unloads, curve = text["/MAT/LAW90/900"]
    assert number(density, 0, 20) == 7.7e-10 and number(stiff, 0, 20) == 21.0
    assert [number(stiff[60:], k, 20) for k in (0, 1)] == [20000.0, 15.0]
    assert [number(unloads[20:], k, 20) for k in (1, 2)] == [1.0, 1.0] and int(curve[:10]) == 33
    assert text["/BRICK/9"] == [native.whole(5, 1, 2, 3, 4, 5, 6, 7, 8)]


def test_what_the_engine_gets_in_its_own_format_is_taken_out_of_the_makers():
    left = cards.without(model(), foams.of(PARTS, model(), SOLIDS))
    assert [card.keyword for card in left] == ["*PART", "*SECTION_SOLID", "*MAT_ELASTIC", "*ELEMENT_SOLID"]
    assert left[0].lines == ["bolt", f"{8:10d}{80:10d}{800:10d}"] and len(left[3].lines) == 1


@pytest.mark.parametrize("other", [model(form=1), model(rates=5.0)])
def test_foam_that_is_asked_for_otherwise_is_refused(other):
    with pytest.raises(Refused, match="unknown_foam"):
        written(other)
