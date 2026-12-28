"""The thin sheets of the car as LS-DYNA would compute them, in the engine's own cards.

The engine's reader turns every shell of a deck into its QEPH element with three points through the thickness and lets it thin out. The deck asks
for something else, and it matters for how a sheet folds:

- **Hourglass control.** Nine tenths of the shells are Belytschko-Tsay elements (ELFORM 2) with one point in the plane, and `*CONTROL_HOURGLASS`
  gives the shapes that this point does not feel a small stiffness of type 4, 0.02 of E. QEPH gives them the full stiffness of the metal. The
  engine has the same element with the same kind of control, of a square with half of LS-DYNA's coefficient: h E t / 8 against QH E t / 4 in the
  plane, h k G t^3 / 12 A against QH k G t^3 / 6 A out of it (LS-DYNA Theory Manual R14, equations 9.36 to 9.38). It has to be the variant
  Ishell 4, which sets these shapes square to rigid motion on warped sheets too, as LS-DYNA does. Ishell 1 does not: a warped steel rim that only
  turns lost 5 % of its energy in 20 ms, and four wheels braked a rolling car with half its weight.
- **Points through the thickness.** LS-DYNA takes three Gauss points, the engine three with one on each surface. A sheet that yields all through
  then carries 0.215 and 0.167 of sigma t^2 in bending (exact: 0.25). Five of the engine's points give 0.229.
- **Thickness.** It stays as it is: `*CONTROL_SHELL` leaves ISTUPD off.
- **Glass** (`*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY`, NUMINT 1) goes when its first point breaks.

**An open fault.** The engine's fully integrated element runs away when a coarse sheet is squeezed until it is no longer convex: one of 301 tubes,
from the same state without any contact too, and with 0.7 of the step. The deck asks for this element (ELFORM 9 and 16) in 31,848 of the car's
358,457 shells, 284 parts: most of them in dashboard, windscreen, doors and seats, and of the front rails the two plates at the joint and six
stiffeners inside. `energy_made` ends such a run, and `energy_made_in` names the part.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...contract import Refused
from . import cards as lsdyna
from . import native
from .cards import Card

BELYTSCHKO_TSAY, FULLY_INTEGRATED = 4, 12  # the engine's own elements that stand for ELFORM 2, and for 9 and 16
POINTS = {3: 5, 2: 3, 1: 1}  # through the thickness: LS-DYNA's -> the engine's that bend most alike
READING = f"as LS-DYNA: ELFORM 2 as Ishell {BELYTSCHKO_TSAY}, 9 and 16 as Ishell {FULLY_INTEGRATED}, thickness kept"
PLASTIC = "*MAT_PIECEWISE_LINEAR_PLASTICITY"
GLASS = "*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY"
ELASTIC = "*MAT_ELASTIC"


@dataclass(frozen=True)
class Sheet:
    part: int
    title: str
    section: int
    material: int


def of(parts: dict[int, tuple[str, int, int]], cards: list[Card], shells: np.ndarray) -> list[Sheet]:
    """The parts of shells that bend."""
    laws = {lsdyna.ints(card.lines[0][:10])[0]: card.keyword for card in cards if card.keyword.startswith("*MAT")}
    drawn = np.unique(shells[:, 1]).tolist()
    return [Sheet(number, *parts[number]) for number in drawn if laws[parts[number][2]] in (PLASTIC, GLASS, ELASTIC)]


def cards(sheets: list[Sheet], model: list[Card], shells: np.ndarray, control: Card, thickness: dict[int, float],
          strength: dict[int, float]) -> str:  # fmt: skip
    """Parts, sections, laws and elements. `control`: the deck's hourglass control; the factors are those of an experiment, by part."""
    sections = {lsdyna.ints(card.lines[0][:10])[0]: card for card in model if card.keyword == "*SECTION_SHELL"}
    laws = {lsdyna.ints(card.lines[0][:10])[0]: card for card in model if card.keyword.startswith("*MAT")}
    kind, hold = lsdyna.ints(control.lines[0][:10])[0], lsdyna.number(control.lines[0], 1)
    if kind not in (4, 5):
        raise Refused("other_hourglass_control", f"type {kind}: only the stiff ones, 4 and 5, have their like here")
    order = np.argsort(shells[:, 1], kind="stable")
    ends = np.searchsorted(shells[order, 1], [[sheet.part, sheet.part + 1] for sheet in sheets])
    text = []
    for sheet, (first, last) in zip(sheets, ends, strict=True):
        law, title = laws[sheet.material], sheet.title
        text.append(native.part(sheet.part, title, sheet.section, sheet.material))
        text.append(
            _section(sheet, sections[sheet.section], law.keyword == ELASTIC, 2 * hold, thickness.get(sheet.part, 1.0))
        )
        text.append(_law(sheet, law, strength.get(sheet.part, 1.0)))
        text.append(native.shells(sheet.part, shells[order[first:last]][:, [0, 2, 3, 4, 5]].tolist()))
    return "".join(text)


def _section(sheet: Sheet, card: Card, elastic: bool, hold: float, factor: float) -> str:
    _, form, shear, points = (lsdyna.number(card.lines[0], k) for k in range(4))
    if form not in (2, 9, 16) or points not in POINTS:
        raise Refused("unknown_shell", f"part {sheet.part} has shells of type {form:g} with {points:g} points")
    mine = BELYTSCHKO_TSAY if form == 2 else FULLY_INTEGRATED
    through = 0 if elastic else POINTS[int(points)]  # what only bends back needs no points
    thick = factor * lsdyna.number(card.lines[1], 0)
    return native.sheet(sheet.section, sheet.title, thick, through, mine, hold if form == 2 else 0.0, shear or 1.0)


def _law(sheet: Sheet, card: Card, factor: float) -> str:
    _, density, young, poisson, start, tangent, breaks = (lsdyna.number(card.lines[0], k) for k in range(7))
    if card.keyword == ELASTIC:
        return native.elastic(sheet.material, sheet.title, density, young, poisson)
    rate, power, curve = (lsdyna.number(card.lines[1], k) for k in range(3))
    hardening = tangent * young / (young - tangent)
    glass = card.keyword == GLASS
    law = native.plastic(sheet.material, sheet.title, density, young, poisson, start, hardening, rate, power, int(curve), factor,
                         breaks if glass else 0.0)  # fmt: skip
    return law + (native.tears(sheet.material, breaks) if breaks and not glass else "")


def without(cards: list[Card], sheets: list[Sheet]) -> list[Card]:
    """The makers' cards without those that the engine gets in its own format."""
    parts = {sheet.part for sheet in sheets}
    gone = {"*SECTION_SHELL": {sheet.section for sheet in sheets}, "*MAT": {sheet.material for sheet in sheets}}
    return [new for card in cards if (new := _without(card, parts, gone))]


def _without(card: Card, parts: set[int], gone: dict[str, set[int]]) -> Card | None:
    if card.keyword == "*ELEMENT_SHELL":
        return Card(card.keyword, [line for line in card.lines if line.strip() and int(line[8:16]) not in parts])
    if card.keyword == "*PART":
        pairs = zip(card.lines[::2], card.lines[1::2])
        kept = [line for name, numbers in pairs if int(numbers[:10]) not in parts for line in (name, numbers)]
        return Card(card.keyword, kept) if kept else None
    for keyword, numbers in gone.items():
        if card.keyword.startswith(keyword) and int(card.lines[0][:10]) in numbers:
            return None
    return card
