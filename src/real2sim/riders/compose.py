"""From the crew, the big run and the folded bags to the deck of the small run."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..contract import Course, Impact, Refused, Structure, geom
from .cabin import Piece, cut
from .crew import Member
from .model import Handles, Model, Rider, body_solid, fires, pressed_away
from .numbers import Numbers

LOOSE = 0.015  # m that a stiff piece of the cabin may be off the big run's own nodes before it is cut in two
NAMES = ["dashboard", "wheel", "windscreen", "door right", "door left", "pillars", "floor", "rails right", "rails left"]
SEATS = ["seat right", "seat left"]


@dataclasses.dataclass
class Composed:
    text: str
    handles: Handles
    fire: float  # s after the touch, the signal for the bags
    gas: float  # s, their first gas
    pieces: dict[str, Piece]  # of the cabin, in the frame of the deck
    turn: np.ndarray  # (4, 4) from the car's own frame to the deck's

    @property
    def off(self) -> dict[str, float]:
        """Piece of the cabin -> m, the farthest that one of the car's own nodes gets from it."""
        return {name: float(piece.off.max()) for name, piece in self.pieces.items()}

    def carried(self, name: str, near: np.ndarray, row: int) -> np.ndarray:
        """(4, 4) from the car's own frame to where the piece of this name, or its half that is nearest to a place, has gone. `near`: (3,) m, own
        frame; `row`: of the course."""
        piece = nearest(self.pieces, name, geom.transform(self.turn, near))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = piece.turn[row], piece.at(row, np.zeros(3))
        return T @ self.turn


def compose(
    members: list[Member],
    folded: dict[str, np.ndarray],
    car: Structure,
    course: Course,
    impact: Impact,
    numbers: Numbers,
    end: float,
) -> Composed:
    """`folded`: per member the corners of the bag in its own frame, as they come out of the press."""
    turned = np.eye(4)
    turned[:3, :3] = impact.T_world_car[:3, :3]
    here = _moved(course, -impact.T_world_car[:3, 3])
    pieces = {p.name: p for p in cut(car, here, NAMES, LOOSE)}
    seats = {p.name: p for p in cut(car, here, SEATS, np.inf)}
    floor = next(p for name, p in pieces.items() if name.startswith("floor"))
    fire = fires(impact.speed.value, floor, course.t, numbers)
    if not np.isfinite(fire):
        raise Refused("too_soft", "in this crash a rider never flies 7 inches ahead of the car: no bag would fire")
    riders = [Rider(m.name, m.side, _placed(m, turned), m.outfit.curl) for m in members]
    solids = {r.name: body_solid(r.at) for r in riders}
    for r in riders:
        side = "left" if r.side > 0 else "right"
        seat = pressed_away(seats[f"seat {side}"], solids[r.name], numbers.cushion - 0.010)
        rails = nearest(pieces, f"rails {side}", seat.centre)
        pieces[seat.name] = dataclasses.replace(seat, centre=rails.centre, turn=rails.turn, way=rails.way)
    model = Model(numbers, impact.speed.value, fire)
    model.cabin(list(pieces.values()), course.t, end)
    for r in riders:
        model.rider(r)
    for member, rider in zip(members, riders):
        _held(model, member, rider, solids[rider.name], pieces, turned)
        _bagged(model, member, rider, folded[member.name], turned)
    return Composed(model.finish(), model.handles, fire, fire + numbers.gas_after, pieces, turned)


def _held(model: Model, member: Member, rider: Rider, solid, pieces: dict[str, Piece], turned: np.ndarray) -> None:
    n, side = model.n, "left" if rider.side > 0 else "right"
    line, lap = (geom.transform(turned, x) for x in (member.shoulder, member.lap))
    pillar, rails = nearest(pieces, "pillars", line[0]), nearest(pieces, f"rails {side}", line[-1])
    model.belt(rider, line, lap, 0.003, solid, (pillar.name, line[0]), rails.name)
    nodes = model.skins[rider.name][1]

    def of(*kinds: str) -> np.ndarray:
        return np.concatenate([its for body, its in nodes.items() if body.partition("_")[0] in kinds])

    sat = of("pelvis", "thigh", "chest", "abdomen", "head")
    model.against(f"{rider.name} on the seat", sat, [f"seat {side}"], n.cushion, 0.4, n.cushion_n_m, 0.3, loaded=True)
    model.against(f"{rider.name} knees", of("shin", "thigh"), ["dashboard"], n.padding, 0.3, n.padding_n_m, 0.3)
    model.against(f"{rider.name} feet", of("foot"), ["floor"], n.padding, 0.5, 1e3, 0.3)
    model.against(
        f"{rider.name} arms", of("hand", "forearm"), ["wheel", "dashboard", f"door {side}"], 0.012, 0.3, 2e4, 0.3
    )
    model.against(f"{rider.name} head", of("head"), ["wheel", "dashboard", "windscreen"], 0.015, 0.3, 3e4, 0.3)


def _bagged(model: Model, member: Member, rider: Rider, folded: np.ndarray, turned: np.ndarray) -> None:
    n, bag, place = model.n, member.bag, turned @ member.bag_place
    driver = member.name == "driver"
    share = (1.0, 1.0) if driver else (model.more_gas, model.longer)
    piece = nearest(model.pieces, member.bag_piece, place[:3, 3]).name
    model.bag(
        rider.name,
        geom.transform(place, folded),
        bag.faces,
        geom.transform(place, bag.x),
        bag.mouth,
        piece,
        n.driver_vent if driver else n.passenger_vent,
        share,
    )
    if bag.strings is not None:
        model.straps(rider.name, bag.strings, bag.strap)
    model.meet(rider, rider.name)
    around = (
        ["wheel", "dashboard", "windscreen", "door left"]
        if driver
        else ["dashboard", "windscreen", "door right", "pillars"]
    )
    model.round_the_bag(rider.name, around)


def _placed(member: Member, turned: np.ndarray) -> dict:
    R = turned[:3, :3]
    return {name: (R @ Q, R @ p) for name, (Q, p) in member.at.items()}


def nearest(pieces: dict[str, Piece], name: str, place: np.ndarray) -> Piece:
    """The piece of this name, or of its halves the one with a corner nearest to a place."""
    its = [p for key, p in pieces.items() if key == name or key.startswith(name + " ")]
    return min(its, key=lambda p: np.linalg.norm(p.x - place, axis=1).min())


def _moved(course: Course, by: np.ndarray) -> Course:
    return dataclasses.replace(course, x0=(course.x0 + by).astype(np.float32))
