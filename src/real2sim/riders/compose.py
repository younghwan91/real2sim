"""From the crew, the big run and the folded bags to the deck of the small run."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..contract import Course, Impact, Refused, Structure, geom
from . import cabin
from .balance import RUBS, at_rest
from .cabin import Piece, Surface
from .crew import Member
from .model import Handles, Model, Rider, body_solid, fires, pressed_away
from .numbers import Numbers

FRAME = 0.030  # m before the cover of a seat: there its foam is pressed on to its frame. What of an arm begins nearer would be caught
SITS = ("pelvis", "thigh", "chest", "abdomen", "head")  # what of a rider lies in the foam of his seat
APART = 0.025  # m between two of his corners that feel it
LOOSE = 0.015  # m that a corner of the cabin may be off the big run's own node before more pieces carry it
NAMES = ["dashboard", "wheel", "windscreen", "door right", "door left", "pillars", "floor", "rails right", "rails left"]


@dataclasses.dataclass
class Composed:
    """The deck's axes are those of the world, its origin lies where that of the car's own frame lies at the first touch, its clock begins there."""

    text: str
    handles: Handles
    fire: float  # s, the signal for the bags
    gas: float  # s, their first gas
    pieces: dict[str, Piece]  # of the cabin
    loose: dict[
        str, tuple[int, float, float]
    ]  # surface of the cabin -> how many pieces carry it, m that 98 % of its corners stay within, and all
    stands: np.ndarray  # (4, 4) from the own frame of the car to the world at the first touch

    @property
    def turn(self) -> np.ndarray:
        """(4, 4) from the own frame of the car to that of the deck."""
        T = self.stands.copy()
        T[:3, 3] = 0
        return T

    def stands_off(self, impact: Impact) -> float:
        """m between where the cabin has a head at the touch and where the film has it."""
        head = np.array([-2.0, 0.0, 1.2])
        return float(np.linalg.norm(geom.transform(self.stands, head) - geom.transform(impact.T_world_car, head)))

    def carried(self, name: str, near: np.ndarray, row: int) -> np.ndarray:
        """(4, 4) from the own frame of the car to where the piece of this name, or its half that is nearest to a place, has gone. `near`: (3,) m,
        own frame; `row`: of the course."""
        piece = nearest(self.pieces, name, geom.transform(self.turn, near))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = piece.turn[row], piece.at(row, np.zeros(3))
        return T @ self.turn


def compose(
    members: list[Member], folded: dict[str, np.ndarray], car: Structure, course: Course, impact: Impact, numbers: Numbers, end: float
) -> Composed:  # fmt: skip
    """`folded`: per member the corners of the bag in its own frame, as they come out of the press. `end`: s after the touch."""
    if impact.ahead()[0] < 0.999:
        raise Refused("drives_elsewhere", "the riders' run is written for a car that drives along +x of the world")
    stands = cabin.stands(car, course)
    here = dataclasses.replace(course, x0=(course.x0 - stands[:3, 3]).astype(np.float32))
    surfaces = {name: cabin.carried(car, here, name, LOOSE) for name in NAMES}
    pieces = {piece.name: piece for surface in surfaces.values() for piece in surface.pieces}
    loose = {
        name: (len(its.pieces), *(float(np.quantile(its.off, q)) for q in (0.98, 1.0)))
        for name, its in surfaces.items()
    }
    speed, clock = impact.speed.value, course.t
    fire = fires(speed, next(p for name, p in pieces.items() if name.startswith("rails")), clock, numbers)
    if not np.isfinite(fire):
        raise Refused("too_soft", "in this crash a rider never flies 7 inches ahead of the car: no bag would fire")
    made = Composed("", Handles(), fire, fire + numbers.gas_after, pieces, loose, stands)
    riders = []
    for m in members:
        rims = {hand: geom.transform(made.turn, rim) for hand, rim in m.holds.items()}
        holds = {hand: (rim, nearest(pieces, "wheel", rim).name) for hand, rim in rims.items()}
        riders.append(Rider(m.name, m.side, _placed(m, made.turn), m.outfit.curl, holds))
    solids = {r.name: body_solid(r.at) for r in riders}
    for r in riders:  # a seat goes with its rails, and has made room for who sits on it
        side = "left" if r.side > 0 else "right"
        seat = cabin.carried(car, here, f"seat {side}", np.inf)
        rails, [own] = nearest(pieces, f"rails {side}", seat.x.mean(0)), seat.pieces
        room = pressed_away(seat.x, solids[r.name], numbers.cushion - numbers.sunk)
        for name, faces in zip((f"seat {side}", f"back {side}"), _cushion_and_back(room, seat.faces)):
            used, number = np.unique(faces, return_inverse=True)
            pieces[name] = dataclasses.replace(own, name=name, centre=rails.centre, turn=rails.turn, way=rails.way)
            surfaces[name] = Surface(name, room[used], number.reshape(-1, 4), np.zeros(len(used), int), [pieces[name]])
    model = Model(numbers, speed, fire)
    model.cabin(list(surfaces.values()), clock, end)
    for r in riders:
        model.rider(r)
    for member, rider in zip(members, riders):
        _held(model, member, rider, pieces, made.turn)
        _bagged(model, member, rider, folded[member.name], made.turn)
    made.text, made.handles = model.finish(), model.handles
    return made


def _cushion_and_back(x: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The facets of a seat that look up or down, and those that look ahead or back."""
    out = np.cross(x[faces[:, 2]] - x[faces[:, 0]], x[faces[:, 3]] - x[faces[:, 1]])
    ahead = np.abs(out[:, 0]) > np.abs(out[:, 2])
    return faces[~ahead], faces[ahead]


def _held(model: Model, member: Member, rider: Rider, pieces: dict[str, Piece], turned: np.ndarray) -> None:
    n, side = model.n, "left" if rider.side > 0 else "right"
    shoulder, lap = (strip.moved(turned) for strip in (member.shoulder, member.lap))
    pillar, rails = nearest(pieces, "pillars", shoulder.line[0]), nearest(pieces, f"rails {side}", shoulder.line[-1])
    model.belt(rider, shoulder, lap, pillar.name, rails.name)
    roof, cloth = geom.transform(turned, member.roof), model.handles.cloth[f"belt {rider.name} shoulder"]
    for number, corner in enumerate(cloth[member.ends()], 1):
        model.tape(f"{rider.name} {number}", roof, int(corner), nearest(pieces, "pillars", roof).name)
    nodes = model.skins[rider.name][1]

    def of(*kinds: str) -> np.ndarray:
        return np.concatenate([its for body, its in nodes.items() if body.partition("_")[0] in kinds])

    sat = {body: _thinned(its, model.places(its)) for body, its in nodes.items() if body.partition("_")[0] in SITS}
    seat = [f"seat {side}", f"back {side}"]
    rest = at_rest(
        rider.at,
        {body: model.places(its) for body, its in sat.items()},
        *(model.shapes[part] for part in seat),
        n.cushion,
    )
    model.rests[rider.name] = rest
    everything = np.concatenate(list(sat.values()))
    for part, thick in zip(seat, (n.cushion, rest.back)):
        model.lies_on(f"{rider.name} on the {part}", everything, part, thick, RUBS, rest.foam)
    model.against(f"{rider.name} on the frame", everything, seat, FRAME, RUBS, n.frame_n_m)
    model.against(f"{rider.name} knees", of("shin", "thigh"), ["dashboard"], n.padding, 0.3, n.padding_n_m)
    model.against(f"{rider.name} feet", of("foot"), ["floor"], n.padding, 0.5, 1e3)
    arms = of("arm", "forearm", "hand")
    clear = arms[_before(model.places(arms), np.concatenate([model.shapes[part][0] for part in seat])) > FRAME]
    model.against(f"{rider.name} arms on the seat", clear, seat, FRAME, RUBS, n.frame_n_m)
    model.on_itself(rider)
    model.beside(f"{rider.name} arms", rider, ("hand", "forearm"), ["wheel", "dashboard", f"door {side}"], 0.012, 2e4)
    model.beside(f"{rider.name} head", rider, ("head",), ["wheel", "dashboard", "windscreen"], 0.015, 3e4)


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


def _thinned(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """One node in every cell of a grid. A layer of centimetres does not feel the difference, and the engine looks for the facets around each."""
    return nodes[np.sort(np.unique(np.floor(x / APART).astype(int), axis=0, return_index=True)[1])]


def _placed(member: Member, turned: np.ndarray) -> dict:
    R = turned[:3, :3]
    return {name: (R @ Q, R @ p) for name, (Q, p) in member.at.items()}


def _before(x: np.ndarray, seat: np.ndarray, beside: float = 0.04) -> np.ndarray:
    """(N,) m by which each place lies ahead of the foremost corner of a seat at its height and side; behind nothing it is as far as one likes."""
    return np.array(
        [
            its[0] - max((q[0] for q in seat[np.abs(seat[:, 1:] - its[1:]).max(1) < beside]), default=-np.inf)
            for its in x
        ]
    )


def nearest(pieces: dict[str, Piece], name: str, place: np.ndarray) -> Piece:
    """The piece of this name, or of its halves the one with a corner nearest to a place."""
    its = [p for key, p in pieces.items() if key == name or key.startswith(name + " ")]
    return min(its, key=lambda p: np.linalg.norm(p.x - place, axis=1).min())
