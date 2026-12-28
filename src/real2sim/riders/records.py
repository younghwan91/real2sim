"""What the engine wrote down of the small run: where its nodes went, and over time the speed of heads, chests and pelvises, the pull of the belts, the
bags, and what the riders do to the cabin."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..contract import Refused
from ..contract.geom import GRAVITY
from ..engines.courant.deck import RUN
from ..engines.courant.files import Histories, read_histories, read_picture
from .compose import Composed
from .hybrid3 import BODIES
from .model import PIECE_KG, Handles
from .numbers import GAS_HEAT, GAS_KG_MOL, PASSENGER_GAS, PASSENGER_TIME, gas_kg
from .outcome import Went, bodies
from .press import corners
from .seen import SENSED

AIR = 101325.0  # Pa
CAR_KG = 1100.0  # of such a car without its riders
VOLUME, PRESSURE, HEAT, HOLES, SPEED = (
    1,
    2,
    4,
    5,
    6,
)  # columns of a bag's history: m3, Pa, K, and m2 and m/s of the gas that leaves it
PULL, LONGER = 1, 7  # and of a spring's
SMOOTH = 0.0005  # s over which a slope is taken
FIRST = 0.002  # s after the touch: until then a rider feels nothing but his weight
STILL = (0.5, 1.5)  # how many times it that may be which holds him up
ENERGIES = ("internal", "contact", "hourglass", "springs", "external", "total")


def went(folder: Path, handles: Handles, end: float) -> Went:
    """The nodes that somebody needs, at the time of every picture. Refuses a run that did not come to its end."""
    pictures = sorted(folder.glob(f"{RUN}A[0-9][0-9][0-9]"))
    last = max(int(np.max(ids)) for its in (handles.cloth, *handles.axes.values()) for ids in its.values())
    t, x = [], []
    for path in pictures:
        picture = read_picture(path)
        t.append(picture.time)
        x.append(corners(picture, last))
    if not t or t[-1] < end - 0.0015:
        raise Refused(
            "engine_stopped",
            f"the small run ends {1e3 * (t[-1] if t else 0):.0f} ms after the touch, not {1e3 * end:.0f}",
        )
    return Went(np.array(t), np.stack(x))


def histories(folder: Path) -> Histories:
    return read_histories(folder / f"{RUN}T01")


def signals(taken: Histories, went: Went, handles: Handles) -> dict[str, np.ndarray]:
    """As `Course.signals`: what an accelerometer in each head, chest and pelvis would measure along the axes of its body, and the energies."""
    turns = {
        (who, body): np.stack([bodies(x, {body: axes[body]})[body][0] for x in went.x]) for who, axes in handles.axes.items() for body in SENSED
    }  # fmt: skip
    made = {}
    for (who, body), turned in turns.items():
        clock, felt = _slope(taken.time, _of(taken, "bodies", handles.bodies[who][body]))
        for k, axis in enumerate("xyz"):
            along = np.stack([np.interp(clock, went.t, turned[:, row, k]) for row in range(3)], 1)
            made[f"accel:{who}_{body}:{axis}"] = np.stack([clock, (felt * along).sum(1)])
    whole = taken.whole
    made |= {f"energy:{name}": np.stack([taken.time, whole[name]]) for name in ENERGIES}
    made["energy:kinetic"] = np.stack([taken.time, whole["kinetic"] + whole["rotation"]])
    made["added_mass"] = np.stack([taken.time, whole["added_mass"] / (whole["mass"] - whole["added_mass"])])
    return {name: signal.astype(np.float32) for name, signal in made.items()}


def held_up(taken: Histories, handles: Handles) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per rider times, and how many times his weight everything around him holds him up with."""
    made = {}
    for who, mains in handles.bodies.items():
        momentum = sum(BODIES[body].kg * _of(taken, "bodies", main)[:, 2] for body, main in mains.items())
        clock, force = _slope(taken.time, momentum)
        made[who] = clock, 1 + force / (GRAVITY * sum(BODIES[body].kg for body in mains))
    return made


def at_the_touch(taken: Histories, handles: Handles) -> dict[str, float]:
    """The same before the crash reaches them. Refuses a run that throws a rider off his seat, or in which something knocks at him that he sits in."""
    made = {
        who: round(float(share[clock < FIRST].mean()), 2) for who, (clock, share) in held_up(taken, handles).items()
    }
    if not all(STILL[0] <= share <= STILL[1] for share in made.values()):
        raise Refused("not_at_rest", f"at the touch the riders are held up with {made} times their weight")
    return made


def vented(taken: Histories, handles: Handles) -> dict[str, dict[str, list[float] | float]]:
    """Per rider what leaves his bag through vents and cloth, a row each millisecond after the touch: kg/s, and K and m/s in the hole; and how much gas it
    gets in all. Whoever draws the smoke of a bag starts from here."""
    made, ms = {}, np.arange(0, 1e3 * taken.time[-1] + 1e-6)
    for who, number in handles.volumes.items():
        inside, holes, speed = (_of(taken, "bags", number)[:, k] for k in (HEAT, HOLES, SPEED))
        kelvin = inside - speed**2 / 2 / GAS_HEAT
        flow = AIR * GAS_KG_MOL / 8.314 / kelvin * holes * speed
        rows = {"ms": 1e3 * taken.time, "kg_s": flow, "kelvin": kelvin, "mps": speed}
        made[who] = {name: np.interp(ms, rows["ms"], its).round(4).tolist() for name, its in rows.items()}
        share = (1.0, 1.0) if who == "driver" else (PASSENGER_GAS, PASSENGER_TIME)
        made[who]["gas_kg"] = round(gas_kg(*share), 4)
    return made


def summary(taken: Histories, handles: Handles) -> dict[str, float | dict[str, float]]:
    """The largest values of the run, for its notes."""
    bags = {who: _of(taken, "bags", number) for who, number in handles.volumes.items()}
    total = taken.whole["total"]
    return {
        "belt_kn": {who: round(float(np.abs(_of(taken, "reels", n)[:, PULL]).max()) / 1e3, 2) for who, n in handles.reels.items()},
        "bag_kpa": {who: round(float(bag[:, PRESSURE].max() - AIR) / 1e3, 1) for who, bag in bags.items()},
        "bag_litres": {who: round(1e3 * float(bag[:, VOLUME].max())) for who, bag in bags.items()},
        "bag_kelvin_at_the_end": {who: round(float(bag[-1, HEAT])) for who, bag in bags.items()},
        "chest_mm": {who: round(1e3 * float(np.abs(_of(taken, "ribs", r.spring)[:, LONGER]).max()), 1) for who, r in handles.ribs.items()},
        "energy_off": round(float(np.abs(total / total[0] - 1).max()), 4),
        "added_mass": round(float((taken.whole["added_mass"] / (taken.whole["mass"] - taken.whole["added_mass"])).max()), 4),
    }  # fmt: skip


def pushed(taken: Histories, handles: Handles, went: Went) -> np.ndarray:
    """(M,) N s along the way of the car that it has taken up from its riders since the touch: through what they touch, and through the rings of the
    shoulder belts."""
    along = sum(_of(taken, "cabin", handles.numbers[main])[:, 0] for main in handles.pieces.values())
    for who, spring in handles.reels.items():
        belt = went.x[:, handles.cloth[f"belt {who} shoulder"][:5] - 1].mean(1) - went.x[:, handles.rings[who] - 1]
        share = np.interp(taken.time, went.t, belt[:, 0] / np.linalg.norm(belt, axis=1))
        pull = _of(taken, "reels", spring)[:, PULL] * share
        along = along + np.r_[0, np.cumsum(np.diff(taken.time) * (pull[1:] + pull[:-1]) / 2)]
    return along


def beyond_their_weight(
    taken: Histories, handles: Handles, went: Went, t: np.ndarray, speed: np.ndarray, kg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Times and N along the way of the car: what the riders push it with, less what `kg` fixed to it would. That is what a run of the car leaves out
    that carries them as weight. `speed`: of the cabin at the times `t`."""
    return _slope(taken.time, pushed(taken, handles, went) + kg * (np.interp(taken.time, t, speed) - speed[0]))


def on_the_car(taken: Histories, made: Composed, went: Went, clock: np.ndarray) -> dict[str, float]:
    """For the notes: how much more or less than their weight fixed to it the riders push the car, and how much farther it goes by that when nothing
    else changes; and the largest share of their momentum that they lose and the car does not get. `clock`: of the course."""
    seat = next(piece for name, piece in made.pieces.items() if name.startswith("rails"))
    kg, speed = len(made.handles.bodies) * sum(body.kg for body in BODIES.values()), np.gradient(seat.way[:, 0], clock)
    t, beyond = beyond_their_weight(taken, made.handles, went, clock, speed, kg)
    moved = way(t, beyond, CAR_KG)
    of_the_cabin = PIECE_KG * len(made.pieces) * np.interp(taken.time, clock, speed)
    left = taken.whole["momentum_x"] - of_the_cabin
    gap = np.abs(left[0] - left - pushed(taken, made.handles, went)).max() / abs(left[0])
    return {
        "riders_kg": round(kg, 1), "more_push_kn": round(float(beyond.max()) / 1e3, 1), "less_push_kn": round(float(beyond.min()) / 1e3, 1),
        "car_moves_mm": round(1e3 * float(moved[np.argmin(np.abs(t - 0.08))]), 1), "momentum_off": round(float(gap), 4),
    }  # fmt: skip


def way(t: np.ndarray, newton: np.ndarray, kg: float) -> np.ndarray:
    """m that a thing of so many kg has gone farther by this force alone, at the times `t`."""
    speed = np.r_[0, np.cumsum(np.diff(t) * (newton[1:] + newton[:-1]) / 2 / kg)]
    return np.r_[0, np.cumsum(np.diff(t) * (speed[1:] + speed[:-1]) / 2)]


def _of(taken: Histories, title: str, number: int) -> np.ndarray:
    return taken.things[title, number]


def _slope(t: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean slope over `SMOOTH`, at the middles of those spans."""
    k = max(1, round(SMOOTH / float(np.median(np.diff(t)))))
    long = t[k:] - t[:-k]
    return (t[k:] + t[:-k]) / 2, (values[k:] - values[:-k]) / (long[:, None] if values.ndim == 2 else long)
