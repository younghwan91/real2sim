"""The thin sheets in the engine's own cards, against what the makers' cards ask for."""

import numpy as np
import pytest

from real2sim.contract import Refused
from real2sim.engines.courant import native, sheets
from real2sim.engines.courant.cards import Card, number

SHELLS = np.array([[1, 7, 11, 12, 13, 14], [2, 7, 12, 15, 13, 13], [3, 8, 21, 22, 23, 24]])
PARTS = {7: ("rail", 70, 700), 8: ("window", 80, 800)}


def law(keyword: str, material: int, start: float, breaks: float, curve: int = 0) -> Card:
    first = f"{material:10d}{7.89e-9:10.3e}{2.1e5:10.3e}{0.3:10.3f}{start:10.1f}{1000.0:10.1f}{breaks:10.3f}"
    return Card(keyword, [first, f"{8000.0:10.1f}{8.0:10.1f}{curve:10d}", "", ""])


def model(form: int = 2, points: int = 3) -> list[Card]:
    return [
        Card("*SECTION_SHELL", [f"{70:10d}{form:10d}{0.833:10.3f}{points:10d}", f"{1.6:10.3f}" * 4]),
        Card("*SECTION_SHELL", [f"{80:10d}{2:10d}{0.833:10.3f}{1:10d}", f"{3.5:10.3f}" * 4]),
        law(sheets.PLASTIC, 700, 400.0, 0.25), law(sheets.GLASS, 800, 40.0, 0.001),
    ]  # fmt: skip


def written(cards: list[Card], thickness=None, strength=None, control: str = f"{4:10d}{0.02:10.2f}") -> dict[str, list[str]]:  # fmt: skip
    """The lines under each keyword of the engine."""
    text = sheets.cards(sheets.of(PARTS, cards, SHELLS), cards, SHELLS, Card("*CONTROL_HOURGLASS", [control]), thickness or {}, strength or {})  # fmt: skip
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        if line.startswith("/"):
            lines = found.setdefault(line, [])
        else:
            lines.append(line)
    return found


def test_a_sheet_gets_the_element_the_hourglass_control_and_the_points_that_its_deck_asks_for():
    title, flags, hold, through = written(model())["/PROP/SHELL/70"]
    assert title == "rail" and int(flags[:10]) == sheets.BELYTSCHKO_TSAY
    assert number(hold, 0, 20) == 0.04  # twice QH, see the docstring of the module
    assert int(through[:10]) == 5 and number(through[20:], 0, 20) == 1.6
    assert int(written(model(form=16))["/PROP/SHELL/70"][1][:10]) == sheets.FULLY_INTEGRATED


def test_what_only_bends_back_gets_the_element_that_loses_nothing_while_it_rolls():
    rubber = Card(sheets.ELASTIC, [f"{700:10d}{1.75e-9:10.3e}{300.0:10.1f}{0.3:10.3f}"])
    tyre = written([rubber if card.lines[0][:10].strip() == "700" else card for card in model()])
    assert int(tyre["/PROP/SHELL/70"][1][:10]) == sheets.FULLY_INTEGRATED and "/MAT/ELAST/700" in tyre


def test_an_experiment_scales_the_thickness_and_the_whole_flow_curve_of_its_parts():
    plain, changed = written(model()), written(model(), {7: 1.2}, {7: 0.8})
    assert number(changed["/PROP/SHELL/70"][3][20:], 0, 20) == pytest.approx(1.92)
    before, after = (np.array([number(x["/MAT/COWPER/700"][3], k, 20) for k in (0, 1)]) for x in (plain, changed))
    np.testing.assert_allclose(
        before, [400.0, 1000 * 2.1e5 / (2.1e5 - 1000)]
    )  # start, and the slope over plastic strain
    np.testing.assert_allclose(after, 0.8 * before)
    assert plain["/MAT/COWPER/700"][4:] == changed["/MAT/COWPER/700"][4:]  # rate, breaking and curve are as they were
    assert plain["/MAT/COWPER/800"] == changed["/MAT/COWPER/800"]


def test_a_curve_takes_the_factor_as_its_own_scale():
    curved = [law(sheets.PLASTIC, 700, 400.0, 0.0, curve=5) if card.lines[0][:10].strip() == "700" else card for card in model()]  # fmt: skip
    *_, last = written(curved, strength={7: 0.8})["/MAT/COWPER/700"]
    assert int(last[:10]) == 5 and number(last[20:], 0, 20) == 0.8


def test_triangles_and_squares_keep_their_numbers():
    text = written(model())
    assert text["/SHELL/7"] == [native.whole(1, 11, 12, 13, 14)] and text["/SH3N/7"] == [native.whole(2, 12, 15, 13)]


def test_what_it_does_not_know_is_refused():
    with pytest.raises(Refused, match="unknown_shell"):
        written(model(form=6))
    with pytest.raises(Refused, match="other_hourglass_control"):
        written(model(), control=f"{1:10d}{0.1:10.2f}")
