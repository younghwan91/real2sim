"""The makers' files, set up for one crash: what the engine's starter reads.

The files stay as they are published. A run gets their cards in two parts: a main file in the engine's own format (`native.py`), which holds what
its reader of LS-DYNA files loses or reads otherwise, and which includes the rest in the makers' format. In the main file stand

- the thin sheets (`sheets.py`), soft foam (`foams.py`), the spot welds, the accelerometers, the car's contact with itself;
- all rigid bodies with a node of their own in the middle, and how they begin to move: the reader leaves the rigid parts of this car, 52 kg of
  wheels and hubs, at rest while the car around them drives;
- for a car that has to settle on its springs first, one more rigid body, see `settling.py`.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from itertools import pairwise
from pathlib import Path

import numpy as np

from ...contract import Load, Refused
from . import cards as lsdyna
from . import foams, native, sheets
from .cards import Card

RUN, MAKERS = "run", "car.key"  # names of the main file and of the cards that stay in their format
UNITS = Card("*CONTROL_UNITS", ["mm        sec       mtrc_ton  K"])
OWN = 90_000_000  # the numbers of what this area adds begin here, far above those of the car
SENSORS, WELDS, FLOOR, ITSELF = OWN + 5_000_000, OWN + 100_000, OWN + 70_000, OWN + 75_000
TYRES = "tyres"  # title of the history of what the floor takes up under them
# Of the makers' combining file: the options, the contacts and gravity. The rest is this run's own
AROUND = (
    "*PARAMETER", "*CONTROL_TIMESTEP", "*CONTROL_CONTACT", "*CONTROL_SHELL", "*CONTROL_SOLID", "*CONTROL_OUTPUT", "*CONTROL_ENERGY",
    "*CONTROL_ACCURACY", "*CONTROL_HOURGLASS", "*CONTACT", "*SET_PART", "*LOAD_BODY", "*DEFINE_CURVE",
)  # fmt: skip
# Of the model, what the main file holds
NATIVELY = (
    "*CONSTRAINED_NODAL_RIGID_BODY", "*CONSTRAINED_EXTRA_NODES_SET", "*CONSTRAINED_RIGID_BODIES", "*CONSTRAINED_SPOTWELD",
    "*ELEMENT_SEATBELT_ACCELEROMETER", "*DATABASE", "*SET_NODE_GENERAL",
)  # fmt: skip


@dataclass
class RigidBody:
    title: str
    parts: list[int]  # empty: only nodes
    nodes: np.ndarray  # their numbers
    main: int = 0  # the number of the node in its middle, which stands for all


@dataclass
class Motion:
    """How parts begin to move: with the car, and those of an axle turning as well."""

    parts: list[int]
    centre: list[float] | None  # a point of the axis, or None: it does not turn


@dataclass(frozen=True)
class Going:
    """How the car comes, along its own axes."""

    ahead: float  # mm/s
    left: float
    rolls: bool  # or its wheels stand still

    def spin(self, axis: list[float]) -> float:
        """rad/s of a wheel about y, whose axis is so high above the floor."""
        return self.ahead / axis[2] if self.rolls else 0.0


@dataclass
class Car:
    """The cards of the model and of the file that sets a run up around it, mm, s, tonne."""

    model: list[Card]
    around: list[Card]
    loads: list[Card] = field(default_factory=list)

    def of(self, *keywords: str) -> list[Card]:
        return [card for card in self.model if card.keyword in keywords]

    @cached_property
    def places(self) -> dict[int, np.ndarray]:
        lines = [line for card in self.of("*NODE") for line in card.lines if line.strip()]
        return {
            int(line[:8]): np.array([float(line[at : at + 16].strip() or 0) for at in (8, 24, 40)]) for line in lines
        }

    @cached_property
    def shells(self) -> np.ndarray:
        """(F, 6) number, part, four nodes, in the order of the file."""
        return lsdyna.table(self.model, "*ELEMENT_SHELL", 6)

    @cached_property
    def solids(self) -> np.ndarray:
        return lsdyna.table(self.model, "*ELEMENT_SOLID", 10)

    @cached_property
    def parts(self) -> dict[int, tuple[str, int, int]]:
        """Name, section and material."""
        made = {}
        for card in self.of("*PART"):
            for name, line in zip(card.lines[::2], card.lines[1::2]):
                number, section, material = lsdyna.ints(line[:30])
                made[number] = name.strip(), section, material
        return made

    @cached_property
    def sheets(self) -> list[lsdyna.Part]:
        """Its parts that the main file holds, and so are the foams."""
        return sheets.of(self.parts, self.model, self.shells)

    @cached_property
    def foams(self) -> list[lsdyna.Part]:
        return foams.of(self.parts, self.model, self.solids)

    @cached_property
    def node_sets(self) -> dict[int, list[int]]:
        made = {}
        for card in self.of("*SET_NODE_LIST", "*SET_NODE_LIST_TITLE"):
            first, *lines = card.lines[card.keyword.endswith("TITLE") :]
            made[int(first[:10])] = [node for line in lines for node in lsdyna.ints(line) if node]
        return made

    @cached_property
    def part_sets(self) -> dict[int, list[int]]:
        cards = self.of("*SET_PART_LIST_TITLE")
        return {
            int(c.lines[1][:10]): [part for line in c.lines[2:] for part in lsdyna.ints(line) if part] for c in cards
        }

    @cached_property
    def motions(self) -> list[Motion]:
        """From the card that gives the whole car its speed: sets of parts, with the axis for those that also turn."""
        made = []
        for card in self.of("*INITIAL_VELOCITY_GENERATION"):
            for what, where in zip(card.lines[::2], card.lines[1::2]):
                number, kind = lsdyna.ints(what[:20])
                if kind == 1:
                    turns = bool(what[20:30].strip(" 0.+-"))  # a number, or the name of one
                    centre = [lsdyna.number(where, k) for k in range(3)]
                    made.append(Motion(self.part_sets[number], centre if turns else None))
        return made

    @cached_property
    def rigid_bodies(self) -> list[RigidBody]:
        """The rigid parts with what the deck fixes to them, parts that it joins as one body, and the sets of nodes that it calls rigid."""
        made = self._rigid_parts()
        for card in self.of("*CONSTRAINED_NODAL_RIGID_BODY"):
            for line in card.lines:
                number, _, nodes = lsdyna.ints(line[:30])
                made.append(RigidBody(f"nodes {number}", [], np.unique(self.node_sets[nodes or number])))
        for k, body in enumerate(made, 1):
            body.main = OWN + k
        return made

    def _rigid_parts(self) -> list[RigidBody]:
        rigid = {int(card.lines[0][:10]) for card in self.of("*MAT_RIGID")}
        mine = [number for number, (_, _, material) in self.parts.items() if material in rigid]
        pairs = [lsdyna.ints(line)[:2] for card in self.of("*CONSTRAINED_RIGID_BODIES") for line in card.lines]
        joined = {other: main for main, other in pairs}
        fixed: dict[int, list[int]] = {}
        for card in self.of("*CONSTRAINED_EXTRA_NODES_SET"):
            for part, nodes in (lsdyna.ints(line[:20]) for line in card.lines):
                fixed.setdefault(part, []).extend(self.node_sets[nodes])
        made = []
        for main in (part for part in mine if part not in joined):
            its = [main, *(other for other, to in joined.items() if to == main)]
            nodes = np.unique(
                np.concatenate([self.nodes_of(its), *(fixed.get(part, []) for part in its)]).astype(np.int64)
            )
            made.append(RigidBody(self.parts[main][0], its, nodes))
        return made

    def nodes_of(self, parts: list[int] | set[int]) -> np.ndarray:
        """The numbers of the nodes of all shells and solids of these parts."""
        corners = [table[np.isin(table[:, 1], list(parts)), 2:].ravel() for table in (self.shells, self.solids)]
        nodes = np.unique(np.concatenate(corners))
        return nodes[nodes > 0]

    @property
    def with_itself(self) -> Card:
        """The contact that all of the car is in, and that the main file holds. The others stay: from the one inside of foam and rubber the reader
        takes which solids may not be turned inside out."""
        [card] = [card for card in self.around if card.keyword == "*CONTACT_AUTOMATIC_SINGLE_SURFACE"]
        return card

    @property
    def rubs(self) -> native.Friction:
        return native.Friction(*(lsdyna.number(self.with_itself.lines[1], k) for k in range(3)))

    @property
    def touching(self) -> list[int]:
        """The parts that are in the car's contact with itself."""
        joined = {
            int(card.lines[0][:10]): [number for line in card.lines[1:] for number in lsdyna.ints(line) if number]
            for card in self.around if card.keyword == "*SET_PART_ADD"
        }  # fmt: skip
        number = int(self.with_itself.lines[0][:10])
        return [part for its in joined.get(number, [number]) for part in self.part_sets[its]]

    @cached_property
    def values(self) -> dict[str, float]:
        """The deck's parameters by name, those that follow from others too."""
        made: dict[str, float] = {}
        for card in [*self.around, *self.model]:
            for line in card.lines if card.keyword.startswith("*PARAMETER") else ():
                made[line[2:10].strip().upper()] = lsdyna.reckoned(line[10:], made)
        return made

    @cached_property
    def on_nodes(self) -> dict[int, float]:
        """t that the deck and the load put on single nodes."""
        made: dict[int, float] = {}
        for line in (
            line for card in [*self.model, *self.loads] if card.keyword == "*ELEMENT_MASS" for line in card.lines
        ):
            node = int(line[8:16])
            made[node] = made.get(node, 0.0) + lsdyna.reckoned(line[16:32], self.values)
        return made

    @cached_property
    def on_parts(self) -> dict[int, float]:
        """t that the deck spreads over the elements of a part."""
        lines = [line for card in self.of("*ELEMENT_MASS_PART") for line in card.lines if line.strip()]
        return {int(line[:8]): lsdyna.number(line[8:], 0, 16) for line in lines}

    @cached_property
    def welds(self) -> list[list[int]]:
        """Pairs of nodes; in one form of the card a line with the number of the weld stands before each."""
        lines = [line for card in self.of("*CONSTRAINED_SPOTWELD") for line in card.lines]
        lines += [line for card in self.of("*CONSTRAINED_SPOTWELD_ID") for line in card.lines[1::2]]
        return [lsdyna.ints(line[:20]) for line in lines]

    @property
    def gravity(self) -> float:
        """mm/s^2, downwards: what the makers let pull at all times."""
        cards = [card for card in self.around if card.keyword == "*LOAD_BODY_Z"]
        curves = {int(card.lines[0][:10]): card.lines[1] for card in self.around if card.keyword == "*DEFINE_CURVE"}
        return sum(lsdyna.number(c.lines[0], 1) * lsdyna.number(curves[int(c.lines[0][:10])], 1, 20) for c in cards)

    @property
    def step(self) -> float:
        """s: at least so long are the makers' steps, because nodes that would need a smaller one are made heavier."""
        [control] = [card for card in self.around if card.keyword == "*CONTROL_TIMESTEP"]
        share, held = lsdyna.number(control.lines[0], 1) or 0.9, lsdyna.number(control.lines[0], 4)
        if held >= 0:
            raise Refused("no_step", "the deck does not say at which step it wants to be held (DT2MS)")
        return -share * held

    @property
    def accelerometers(self) -> dict[int, tuple[int, int, int]]:
        """The deck's own: number -> its node, and the two that say where its x and its y axis point."""
        lines = [line for card in self.of("*ELEMENT_SEATBELT_ACCELEROMETER") for line in card.lines]
        return {number: tuple(nodes) for number, *nodes in (lsdyna.ints(line[:40]) for line in lines)}


def read(archive: Path) -> Car:
    """The file that includes others is the combining one; what it includes moved, such as a wall, belongs to its own example."""
    with zipfile.ZipFile(archive) as packed:
        texts = {
            Path(name).name: io.TextIOWrapper(packed.open(name), "latin-1").read()
            for name in packed.namelist()
            if name.lower().endswith(".key")
        }
    decks = {name: lsdyna.read(text) for name, text in texts.items()}
    combining = [name for name, deck in decks.items() if any(card.keyword.startswith("*INCLUDE") for card in deck)]
    if len(combining) != 1:
        raise Refused(
            "no_deck", f"one file that puts the others together is needed, {archive.name} has {len(combining)}"
        )
    around = decks[combining[0]]
    included = [card.lines[0].strip() for card in around if card.keyword == "*INCLUDE"]
    model = [card for name in included for card in decks[name] if card.keyword not in ("*KEYWORD", "*TITLE", "*END")]
    return Car(model, around)


# --- the main file ---------------------------------------------------------------------------------


def main_file(car: Car, going: Going, thickness: dict[int, float], strength: dict[int, float], *more: str) -> str:
    """`thickness` and `strength` are an experiment's factors by part, `more` what this run adds."""
    [control] = [card for card in car.around if card.keyword == "*CONTROL_HOURGLASS"]
    return native.file(
        RUN,
        MAKERS,
        sheets.cards(car.sheets, car.model, car.shells, control, thickness, strength),
        foams.cards(car.foams, car.model, car.solids),
        _rigid_bodies(car),
        _start(car, going),
        _welds(car),
        native.itself(ITSELF, "the car with itself", car.touching, car.rubs),
        floor(car, going),
        _accelerometers(car),
        *more,
    )


def _rigid_bodies(car: Car) -> str:
    middles = [np.mean([car.places[node] for node in body.nodes], 0) for body in car.rigid_bodies]
    text = native.nodes([body.main for body in car.rigid_bodies], middles)
    for body in car.rigid_bodies:
        text += native.node_group(body.main, f"nodes of {body.title}", body.nodes)
        text += native.rigid_body(body.main, body.title, body.main, body.main)
    return text


def _start(car: Car, going: Going) -> str:
    """What the rigid bodies begin with; all other nodes get it from the makers' own card."""
    turning = [motion for motion in car.motions if motion.centre]
    groups: dict[int, list[int]] = {k: [] for k in range(len(turning) + 1)}
    spun = [set(self_nodes.tolist()) for self_nodes in (car.nodes_of(motion.parts) for motion in turning)]
    for body in car.rigid_bodies:
        on = [
            k
            for k, nodes in enumerate(spun, 1)
            if (body.parts[0] in turning[k - 1].parts if body.parts else body.nodes[0] in nodes)
        ]
        groups[on[0] if on else 0].append(body.main)
    text = ""
    for k, mains in ((k, mains) for k, mains in groups.items() if mains):
        number, title = OWN + 50_000 + k, "rigid bodies at the start"
        text += native.node_group(number, title, mains)
        if k:
            centre = turning[k - 1].centre
            text += native.frame(number, title, centre)
            text += native.start(number, title, number, going.ahead, going.left, going.spin(centre), number)
        else:
            text += native.start(number, title, number, going.ahead, going.left)
    return text


def _welds(car: Car) -> str:
    """`*CONSTRAINED_SPOTWELD` holds two nodes together like a rigid bar without a mass. The engine's reader makes a spring of 1 g of each."""
    return native.welds(WELDS, "spot welds", car.welds, 1e5, 1e6, 1e-10) if car.welds else ""


def floor(car: Car, going: Going) -> str:
    """One plane for each wheel, as the makers have it, so that the load on each is known. A car that does not roll stands on a platform that is
    towed; what that does after the touch nobody knows, and the tyres slide on it freely."""
    text, wheels = "", car.of("*SET_NODE_GENERAL")
    if not wheels:
        return text
    [rubs] = {lsdyna.number(card.lines[1], 6) for card in car.around if card.keyword == "*RIGIDWALL_PLANAR"}
    friction = rubs if going.rolls else 0.0
    for k, card in enumerate(wheels, 1):
        parts = [part for line in card.lines[1:] if line[:10].strip() == "PART" for part in lsdyna.ints(line[10:])]
        text += native.node_group(FLOOR + k, f"tyre {k}", car.nodes_of(parts)) + native.floor(
            FLOOR + k, f"under tyre {k}", FLOOR + k, friction
        )
    return text + native.history("RWALL", FLOOR, TYRES, "DEF", [FLOOR + k for k in range(1, len(wheels) + 1)])


def _accelerometers(car: Car) -> str:
    text, numbers = "", [SENSORS + number for number in car.accelerometers]
    for number, nodes in zip(numbers, car.accelerometers.values(), strict=True):
        text += native.accelerometer(number, f"accelerometer {number - SENSORS}", *nodes)
    return text + native.history("ACCEL", SENSORS, "accelerometers", "W", numbers) if numbers else ""


# --- what stays in the makers' format --------------------------------------------------------------


def makers_file(car: Car, going: Going) -> str:
    around = [card for card in car.around if card.keyword.startswith(AROUND) and card is not car.with_itself]
    left = lsdyna.without(car.model, [*car.sheets, *car.foams])
    model = [started(new, going) for card in left if (new := _without(card))]
    first = [card for card in around if card.keyword.startswith("*PARAMETER")]
    rest = [card for card in around if not card.keyword.startswith("*PARAMETER")]
    return lsdyna.write([Card("*KEYWORD"), UNITS, *first, *model, *car.loads, *rest, Card("*END")])


def started(card: Card, going: Going) -> Card:
    """The makers' card for how their car begins to move, with this run's speed in the place of theirs."""
    if card.keyword != "*INITIAL_VELOCITY_GENERATION":
        return card
    lines = list(card.lines)
    for k in range(0, len(lines), 2):
        turns = bool(lines[k][20:30].strip(" 0.+-"))
        spin = going.spin([lsdyna.number(lines[k + 1], column) for column in range(3)]) if turns else 0.0
        lines[k] = f"{lines[k][:20]}{spin:10.6g}{going.ahead:10.7g}{going.left:10.7g}{0.0:10.1f}"
    return Card(card.keyword, lines)


def _without(card: Card) -> Card | None:
    if card.keyword.startswith(NATIVELY):
        return None
    if card.keyword == "*MAT_RIGID":  # what is in a rigid body does not bend, whatever it is made of
        return Card("*MAT_ELASTIC", card.lines[:1])
    return card


def load(car: Car, loads: list[Load], reach: float = 100.0) -> None:
    """Puts what the car carries beside its own deck's masses on the nodes of sheets up to `reach` mm around its place, or on the nearest."""
    corners = np.unique(car.shells[:, 2:])
    at = np.array([car.places[node] for node in corners.tolist()])
    lines = []
    for item in loads:
        far = np.linalg.norm(at - 1e3 * np.asarray(item.place), axis=1)
        its = corners[far <= max(reach, far.min())]
        lines += [
            f"{OWN + 900_000 + len(lines) + k:8d}{node:8d}{1e-3 * item.kg / len(its):16.6e}"
            for k, node in enumerate(its.tolist())
        ]
    if lines:
        car.loads.append(Card("*ELEMENT_MASS", lines))


def set_parameters(car: Car, values: dict[str, float]) -> None:
    """Gives parameters that the makers left open another value than theirs, such as the switches of their dummies."""
    lines = [
        (card, k, line[2:10].strip())
        for card in car.around
        if card.keyword == "*PARAMETER"
        for k, line in enumerate(card.lines)
    ]
    if unknown := set(values) - {name for _, _, name in lines}:
        raise Refused(
            "no_parameter",
            f"the deck has {', '.join(name for _, _, name in lines)}, and not {', '.join(sorted(unknown))}",
        )
    for card, k, name in lines:
        if name in values:
            card.lines[k] = f"{card.lines[k][:10]}{values[name]:10.7g}"


def springs(car: Car, forces: dict[int, float]) -> None:
    """Sets the force, N, that a spring of the suspension has at the length at which it stands in the deck, by the number of its curve: the
    curve's level stretch. It is the same as another free length.

    It follows from how the car stands: what its axle carries, by the levers of wheel and pivot, less 18.5 N for every millimetre that the spring
    is shorter than in the deck. For the car of NHTSA test 5677 that is 3020 N in front and 2160 at the rear, for a body that sank by 25.6 and
    50.5 mm on tyres that are flat by 19.9 and 13.0. An earlier reading of its film, 14.0 and 42.6 mm on 15.4 and 10.9, gave 3160 and 2270; the
    makers draw 3320 and 2610.

    With these the car does not quite stay where it was filmed. The tyres of the model flatten less than the real ones, by 7 to 8 mm, and the wheels,
    which went too deep on the way, are still coming up when the body is let go: until then it had to be held down with 2450 N, 0.2 of its weight. By
    an estimate that no course has confirmed yet it stands 6 to 10 mm too high after a tenth of a second. Two things would cure it, by a model of one
    wheel on its tyre and its spring: brakes of 100 1/s and 20 ms more to settle, which leave 11 N of 680; and springs of 2790 and 2010 N, for with
    these ones the wheels push up with 690 N too much even at rest."""
    for card in car.of("*DEFINE_CURVE"):
        force = forces.get(int(card.lines[0][:10]))
        if force is not None:
            pairs = [
                (lsdyna.number(line, 0, 20), lsdyna.number(line, 1, 20)) for line in card.lines[1:] if line.strip()
            ]
            level = next(a[1] for a, b in pairwise(pairs) if a[1] == b[1])
            card.lines[1:] = [f"{x:20.7f}{-force if y == level else y:20.6f}" for x, y in pairs]
