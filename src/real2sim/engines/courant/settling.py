"""The car finds its stance while it already rolls towards the obstacle.

In its deck a car hangs in the air: its springs are as long as they are drawn, its tyres round and empty. The tested one stands on them. So the
body, all but the wheels and what carries them, begins as one rigid piece, which costs little to compute. It goes at the car's speed and is
lowered and tilted, softly, from the stance of the deck to the filmed one. Meanwhile the tyres fill, flatten and roll, and the springs take their
load. Then the body is let go and can bend, a little before the touch. What was computed until then, stresses, gas and the forces of the springs,
simply goes on.

A wheel bounces for a tenth of a second on its tyre, for the deck's dampers are weak. So until the body is let go, what carries the wheels is braked
up and down as well.

Whether it would have found this stance by itself is a question to the springs: what the rigid piece has to be held with at the end is what they
are wrong by, `held_with`. `deck.springs` sets them right.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ...car.build import areas, volumes
from ...contract import Refused, Stance, Structure, geom
from . import native
from .deck import OWN, Car, Going
from .files import Histories

HOLD, CURVES = OWN + 60_000, OWN + 61_000
WHEEL_SIDE = ("front suspension", "rear axle", "wheels")  # groups of `Structure`: what moves against the body
# 1/s, of what does not turn there. 20 to 24 kg bounce with each wheel on a tyre of 190 to 290 N/mm; so braked they are 1.5 mm from rest when the body
# is let go. Without brakes a tyre bore up to 9.8 kN on the way, more than three times its load
BRAKES = {"front suspension": 200.0, "rear axle": 700.0}
G = 9806.0  # mm/s^2, the deck's


@dataclass(frozen=True)
class Times:
    """s from the engine's start."""

    lower: float = 0.04  # until then the body goes to its stance
    release: float = 0.06
    touch: float = 0.065


TIMES = Times()


@dataclass(frozen=True)
class Pose:
    """How the body stands against its deck: leaning by `roll` about x and turned by `pitch` about y around a point of the deck, which goes to
    `sink` below its place."""

    pivot: np.ndarray  # (3,) mm
    sink: float  # mm
    pitch: float  # rad, positive: nose down
    roll: float  # rad, positive: its left side is higher

    def of(self, x: np.ndarray) -> np.ndarray:
        """(..., 3) mm of the deck -> in the stance."""
        turn = geom.quat_to_mat(geom.rotvec_to_quat(np.array([self.roll, self.pitch, 0.0])))
        return self.pivot + (x - self.pivot) @ turn.T - [0.0, 0.0, self.sink]


def pose(structure: Structure, stance: Stance, pivot: np.ndarray, roll: float) -> Pose:
    """Through what the body sank at the middle of each axle."""
    if len(structure.axles) != 2:
        raise Refused("axles", f"the stance of a car with {len(structure.axles)} axles")
    ahead = np.array([1e3 * axle.place[0] for axle in structure.axles])
    sink = np.array([1e3 * q.value for q in stance.sink])
    slope = (sink[1] - sink[0]) / (ahead[1] - ahead[0])  # mm lower per mm ahead
    return Pose(pivot, float(sink[0] + slope * (pivot[0] - ahead[0])), float(np.arctan(slope)), roll)


def held(car: Car, structure: Structure) -> np.ndarray:
    """The numbers of the nodes that make up the rigid piece: of the body's parts, of the rigid bodies that hold on to it by their main nodes, and
    of what hangs on nothing else, such as the masses of the dummies."""
    rows = {row for name in WHEEL_SIDE for row in structure.groups.get(name, ())}
    if not rows:
        raise Refused(
            "no_suspension",
            f"a car whose groups are {', '.join(structure.groups)}: nothing says what carries its wheels",
        )
    body = leading(car, car.nodes_of({part.id for row, part in enumerate(structure.parts) if row not in rows}))
    masses = [int(line[8:16]) for card in car.model if card.keyword == "*ELEMENT_MASS" for line in card.lines]
    in_bodies = np.concatenate([rigid.nodes for rigid in car.rigid_bodies])
    loose = np.setdiff1d(masses, np.concatenate([car.nodes_of(set(car.parts)), in_bodies]))
    return np.union1d(body, loose).astype(np.int64)


def leading(car: Car, nodes: np.ndarray) -> np.ndarray:
    """The numbers of the nodes that all of these follow: themselves, the main node of a rigid body in the place of its own, and none that the deck
    ties to a surface."""
    [tied] = [card for card in car.model if card.keyword == "*CONTACT_TIED_SHELL_EDGE_TO_SURFACE"]
    followers = car.nodes_of(set(car.part_sets[int(tied.lines[0][:10])]))
    wanted = set(nodes.tolist())
    mains = [rigid.main for rigid in car.rigid_bodies if not wanted.isdisjoint(rigid.nodes.tolist())]
    in_bodies = np.concatenate([rigid.nodes for rigid in car.rigid_bodies])
    return np.union1d(np.setdiff1d(nodes, np.concatenate([followers, in_bodies])), mains).astype(np.int64)


def braked(car: Car, structure: Structure, group: str) -> np.ndarray:
    """The same of what does not turn in a group."""
    turning = {row for axle in structure.axles for row in axle.parts}
    still = car.nodes_of({structure.parts[row].id for row in structure.groups[group] if row not in turning})
    rolling = car.nodes_of({structure.parts[row].id for row in turning})
    return np.setdiff1d(leading(car, still), leading(car, rolling))


def centre(car: Car, structure: Structure, nodes: np.ndarray) -> np.ndarray:
    """(3,) mm: the centre of mass of what these nodes carry. The engine turns the piece about it: 17 cm beside, where the elements alone have
    theirs, a pitch of 11 mrad leaves the whole car 2 mm too high."""
    density = np.array([part.density for part in structure.parts])
    sheet_kg = density * [part.thickness_m for part in structure.parts]
    sheet, block = structure.nodes[structure.shells], structure.nodes[structure.solids]
    kg = np.concatenate([areas(sheet) * sheet_kg[structure.shell_part], volumes(block) * density[structure.solid_part]])
    part = np.concatenate([structure.shell_part, structure.solid_part])
    more = 1e3 * np.array([car.on_parts.get(its.id, 0.0) for its in structure.parts])
    kg += kg * (more / np.bincount(part, kg, len(more)))[part]
    in_it = np.isin(structure.node_ids, nodes)
    inside = np.concatenate([in_it[structure.shells].any(1), in_it[structure.solids].any(1)])
    at, held_too = 1e3 * np.concatenate([sheet.mean(1), block.mean(1)])[inside], set(nodes.tolist())
    single = {node: 1e3 * tonnes for node, tonnes in car.on_nodes.items() if node in held_too}
    places = {int(n): 1e3 * x for n, x in zip(structure.node_ids[in_it], structure.nodes[in_it])} | car.places
    if single:
        at = np.concatenate([at, [places[node] for node in single]])
    return np.average(at, axis=0, weights=[*kg[inside], *single.values()])


def cards(nodes: np.ndarray, brakes: dict[str, np.ndarray], stands: Pose, going: Going, times: Times) -> str:
    """The rigid piece, what holds and drives it, and its release; and the brakes, whose nodes are given by the names of `BRAKES`."""
    names = {direction: CURVES + k for k, direction in enumerate(("X", "Y", "Z", "XX", "YY", "ZZ"), 1)}
    way = {
        "X": [(0, going.ahead), (1, going.ahead)],
        "Y": [(0, going.left), (1, going.left)],
        "Z": softly(-stands.sink, times.lower),
        "XX": softly(stands.roll, times.lower),
        "YY": softly(stands.pitch, times.lower),
    }
    text = (
        native.nodes([HOLD], [stands.pivot])
        + native.node_group(HOLD, "the body", nodes)
        + native.at_time(HOLD, "let go", times.release)
    )
    text += native.rigid_body(HOLD, "the body until it is let go", HOLD, HOLD, HOLD)
    text += native.node_group(HOLD + 1, "its main node", [HOLD]) + native.start(
        HOLD, "its start", HOLD + 1, going.ahead, going.left
    )
    for direction, number in names.items():
        text += native.curve(number, f"speed {direction}", way.get(direction, [(0, 0), (1, 0)]))
        text += native.driven(number, f"held {direction}", HOLD + 1, direction, number, times.release)
    for number, (name, its) in enumerate(brakes.items(), HOLD + 2):
        text += native.node_group(number, name, its)
        text += native.brake(number, name, number, BRAKES[name], times.release)
    return text + native.history("RBODY", HOLD, "held", "DEF", [HOLD])


def softly(way: float, time: float, steps: int = 100) -> list[tuple[float, float]]:
    """Speeds over time that add up to a way: from rest to rest."""
    t = np.linspace(0, time, steps + 1)
    speed = way / time * (1 - np.cos(2 * np.pi * t / time))
    return [*zip(t.tolist(), speed.tolist(), strict=True), (10 * time, 0.0)]


def held_with(histories: Histories, listing: str, times: Times) -> dict[str, float]:
    """What kept the piece in its stance in the last fifth of the time that it had to come to rest: 0 for springs that carry the car as it was
    filmed. The history has what the rest of the car has pushed it with since the start, the starter's listing what it weighs."""
    t, pushed = histories.time, histories.things["held", HOLD]
    ends = [times.release - (times.release - times.lower) / 5, times.release]
    since, until = (np.array([np.interp(end, t, column) for column in pushed.T]) for end in ends)
    mean = (until - since) / (ends[1] - ends[0])
    [tonnes] = re.findall(rf"RIGID BODY ID +{HOLD}\n(?:.*\n){{1,2}} +NEW MASS +(\S+)", listing)
    return {"held_up_n": G * float(tonnes) - float(mean[2]), "held_nose_down_nm": -float(mean[4]) / 1e3}
