"""A crash as instruments see it: accelerometers on the car and load cells behind the wall, of a test, of a computed course or of a published run.

All of them become a `Record`, on the clock of their own first touch and through the same filters, so that any two can be compared by one code.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ...contract import Course, Impact, Structure
from . import channels
from .rating import Rating, rate
from .rules import Rules

DT = 1e-4  # s, the clock of the laboratory
BEFORE = 0.02  # s before the touch
STANDARD_G = 9.80665  # m/s^2
SEATS = (
    "left_rear_seat",
    "right_rear_seat",
)  # both ends of the cross-member below the rear seat; the cabin moves as they do
CHANNELS = {  # sensor of the car model -> the laboratory's words for the same place
    "left_rear_seat": "LEFT REAR SEAT CROSSMEMBER X",
    "right_rear_seat": "RIGHT REAR SEAT CROSSMEMBER X",
    "engine_top": "TOP OF ENGINE X",
    "engine_bottom": "BOTTOM OF ENGINE X",
    "left_caliper": "LEFT BRAKE CALIPER X",
    "right_caliper": "RIGHT BRAKE CALIPER X",
}
CELLS = "BARRIER FORCE - "
BRAKES = {
    "left_caliper": "upright",
    "right_caliper": "uprightR",
}  # the model has no sensor there: the part that carries the brake
GOOD_S = {"engine_bottom": 0.027}  # s after the touch: then it leaves the sensor above it behind and never comes back


@dataclass(frozen=True)
class Record:
    """Everything along the car's way, every `DT` from `BEFORE` the touch on. NaN where the instrument had failed or the course has ended."""

    t: np.ndarray  # (M,) s after the touch
    speed: dict[str, np.ndarray]  # m/s
    acceleration: dict[str, np.ndarray]  # m/s^2
    force: np.ndarray | None  # N, on the wall
    cells: dict[str, np.ndarray]  # N, unfiltered, by the group of load cells

    @property
    def way(self) -> np.ndarray:
        """(M,) m, how far the cabin has gone since the touch, by both sensors below the rear seat."""
        speed = np.mean([self.speed[name] for name in SEATS], axis=0)
        way = np.cumsum(speed) * DT
        return way - way[np.searchsorted(self.t, 0.0)]


def _record(
    accelerations: dict[str, np.ndarray], forces: dict[str, np.ndarray], t: np.ndarray, speed: float, rules: Rules
) -> Record:
    """From raw signals on the clock `t`. Speeds are integrated from `speed` at the touch."""

    def filtered(x: np.ndarray, channel_class: float) -> np.ndarray:
        known = np.isfinite(x)
        out = np.full_like(x, np.nan)
        out[known] = channels.low_pass(x[known], DT, channel_class)
        return out

    speeds = {}
    for name, x in accelerations.items():
        v = np.cumsum(filtered(x, rules.speed_class)) * DT
        speeds[name] = v - v[np.searchsorted(t, 0.0)] + speed
    whole = filtered(np.sum(list(forces.values()), 0), rules.force_class) if forces else None
    return Record(t, speeds, {n: filtered(x, rules.force_class) for n, x in accelerations.items()}, whole, forces)


def measured(path: Path, touch: float, speed: float, rules: Rules) -> Record:
    """A test. `touch`: s after the trigger."""
    given = channels.read(path)
    end = max(c.t[-1] for c in given) - touch
    t = np.arange(round(-BEFORE / DT), int(end / DT)) * DT

    def at(c: channels.Channel) -> np.ndarray:
        return np.interp(t + touch, c.t, c.x, right=np.nan)

    accelerations = {
        name: at(channels.one(given, words))
        for name, words in CHANNELS.items()
        if any(c.name.startswith(words) for c in given)
    }
    cells = {c.name.removeprefix(CELLS).lower(): -at(c) for c in given if c.name.startswith(CELLS)}
    return _record(accelerations, cells, t, speed, rules)


def computed(course: Course, car: Structure, impact: Impact, rules: Rules) -> Record:
    """A course. Before its signals begin nothing pushes."""
    t = np.arange(round(-BEFORE / DT), int(course.t[-1] / DT)) * DT
    at = lambda name: np.interp(t, *course.signals[name].astype(float), left=0.0, right=np.nan)
    names = [name for name in CHANNELS if f"accel:{name}:x" in course.signals]
    force = {"wall": at("wall_force_x")} if "wall_force_x" in course.signals else {}
    made = _record({name: at(f"accel:{name}:x") for name in names}, force, t, impact.speed.value, rules)
    brakes = {name: _of_part(course, car, part, impact.ahead(), t) for name, part in BRAKES.items()}
    known = {name: channels.low_pass(v, DT, rules.speed_class) for name, v in brakes.items() if v is not None}
    return replace(made, speed=made.speed | known)


def _of_part(course: Course, car: Structure, part: str, ahead: np.ndarray, t: np.ndarray) -> np.ndarray | None:
    """(M,) m/s: how fast the nodes of a part go ahead on average."""
    rows = [row for row, its in enumerate(car.parts) if its.name == part]
    if not rows:
        return None
    way = course.nodes(course.t, car.nodes_of(rows)).astype(float).mean(1) @ ahead
    return np.interp(t, course.t, np.gradient(way, course.t))


def published(speed: float) -> Record:
    """The run of the car model's makers in LS-DYNA, as `makers.toml` has it. Its speeds are scaled to begin with `speed`, which is 0.5 % more."""
    its = tomllib.loads((Path(__file__).parent / "makers.toml").read_text())
    ms = np.arange(len(its["force"]))
    t = np.arange(round(-BEFORE / DT), round((ms[-1] - its["touch_ms"]) * 1e-3 / DT)) * DT
    at = lambda name, begins=0.0: np.interp(t * 1e3 + its["touch_ms"] - begins, ms, its[name])
    begins = its["force_from_ms"]
    return Record(
        t,
        {name: at(f"speed_{side}") / its[f"speed_{side}"][0] * speed for side, name in zip(("left", "right"), SEATS)},
        {name: at(f"acceleration_{side}") * STANDARD_G for side, name in zip(("left", "right"), SEATS)},
        np.where(t * 1e3 + its["touch_ms"] < begins, 0.0, at("force", begins)) * 1e3,
        {},
    )


def compare(real: Record, other: Record, rules: Rules) -> dict[str, float | None]:
    """The numbers of `[[lab]]` and what is told beside them. None: one of the two does not have it."""
    out: dict[str, float | None] = {}
    for name, sensor in (("speed_left", SEATS[0]), ("speed_right", SEATS[1]), ("engine_top", "engine_top")):
        out[name] = _total(_rated(real.speed, other.speed, sensor, real.t, other.t, rules.pulse_s))
    for name, sensor in (("acceleration_left", SEATS[0]), ("acceleration_right", SEATS[1])):
        out[name] = _total(_rated(real.acceleration, other.acceleration, sensor, real.t, other.t, rules.pulse_s))
    for name in ("engine_bottom", "left_caliper", "right_caliper"):
        good = real.t[np.isfinite(real.speed[name])] if name in real.speed else real.t[:0]
        end = min(rules.pulse_s[1], GOOD_S.get(name, np.inf), good[-1] if len(good) else 0.0)
        out[name] = _total(_rated(real.speed, other.speed, name, real.t, other.t, (0.0, end))) if end > 0.01 else None
    out |= dict.fromkeys(("force", "force_shift_ms", "force_peak_off_share", "force_end_off_ms"))
    if real.force is not None and other.force is not None:
        whole = _rated({"wall": real.force}, {"wall": other.force}, "wall", real.t, other.t, rules.pulse_s)
        out["force"], out["force_shift_ms"] = _total(whole), whole and whole.shift_s * 1e3
        out["force_peak_off_share"] = abs(np.nanmax(other.force) / np.nanmax(real.force) - 1)
        ends = [free(r, rules.quiet_n) for r in (real, other)]
        out["force_end_off_ms"] = None if None in ends else abs(ends[1] - ends[0]) * 1e3
    return out


DRIFT = (
    0.7 / 3.6
)  # m/s after `DRIFT_S`: so far the speeds of the two rear accelerometers lie from that of the cabin in the film
DRIFT_S = 0.1
GAIN = 0.03  # of the force: by so much the cells take more momentum than the car loses in the film


def misread(record: Record, by: float) -> Record:
    """The same crash if all instruments were wrong by `by` times what they are known to be wrong by."""
    drift = by * DRIFT * record.t.clip(0) / DRIFT_S
    force = None if record.force is None else record.force * (1 + by * GAIN)
    return replace(record, speed={name: v + drift for name, v in record.speed.items()}, force=force)


def _rated(
    real: dict, other: dict, name: str, t: np.ndarray, u: np.ndarray, span: tuple[float, float]
) -> Rating | None:
    if name not in real or name not in other:
        return None
    clock = np.arange(round(span[0] / DT), round(span[1] / DT)) * DT
    a, b = np.interp(clock, t, real[name]), np.interp(clock, u, other[name])
    return rate(a, b, DT) if np.isfinite(a).all() and np.isfinite(b).all() and clock[-1] <= u[-1] else None


def _total(rating: Rating | None) -> float | None:
    return None if rating is None else rating.total


def free(record: Record, quiet: float) -> float | None:
    """s after the touch: from then on the force on the wall stays below `quiet`. None: the record ends before."""
    pushes = np.flatnonzero(record.force > quiet)
    last = pushes[-1]
    return None if last + 1 >= len(record.t) or np.isnan(record.force[last + 1]) else float(record.t[last + 1])


def change_of_speed(record: Record, sensor: str) -> tuple[float, float] | None:
    """(m/s, s after the touch): what the cabin has lost when it is slowed down no more, the first zero of the filtered acceleration after it
    has stopped."""
    v, a = record.speed[sensor], record.acceleration[sensor]
    after = np.flatnonzero((v < 0) & (a >= 0))
    if not len(after):
        return None
    k = after[0]
    return float(v[np.searchsorted(record.t, 0.0)] - v[k]), float(record.t[k])


def shares(record: Record, rules: Rules) -> dict[str, float]:
    """The share of the momentum that each group of load cells took."""
    pulse = (record.t >= rules.pulse_s[0]) & (record.t < rules.pulse_s[1])
    taken = {name: float(force[pulse].sum()) for name, force in record.cells.items()}
    return {name: x / sum(taken.values()) for name, x in taken.items()}
