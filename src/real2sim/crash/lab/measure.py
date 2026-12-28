"""What people ask about a crash, read off a computed one the way the laboratory measures it on the car.

pushed    m, how far the front is pushed in where it is most: the front end of the outline seen from above, in strips across the car. The
          laboratory's "total length at centerline", and its crush profile C1 to C6 beside it
feet      m, from the front of the driver's seat rail to the sheet in front of the feet, at its nearest place: "foot rest to X"
decel     m/s^2, of the cabin, filtered as crash tests are (CFC 60)
ahead     m, how far the cabin has gone since the first touch
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .digest import Seen

STRIPS = np.linspace(-0.75, 0.75, 16)  # m across the car, the borders of the strips
FEET = {"y": (0.15, 0.55), "z": (0.28, 0.42)}  # m, where the driver's feet stand against the sheet
SEAT = "driver_seat_front"
SENSORS = ("left_rear_seat", "right_rear_seat")
CFC = 60  # channel class for what brakes a car as a whole


def curves(seen: Seen, clock: np.ndarray, way: np.ndarray, speed: np.ndarray) -> dict[str, np.ndarray]:
    from ..exam.channels import low_pass  # here, so that only what measures a crash depends on the exam

    signals = seen.course.signals
    felt = [signals[name] for sensor in SENSORS if (name := f"accel:{sensor}:x") in signals]
    felt = felt or [np.stack([clock, np.gradient(speed, clock)])]
    # Each on its own clock: what is thinned out before it is filtered turns fast shaking into slow
    calm = [low_pass(values, float(t[-1] - t[0]) / (len(t) - 1), CFC) for t, values in felt]
    made = {"ahead": way, "decel": -np.mean([np.interp(clock, t, its) for (t, _), its in zip(felt, calm)], 0)}
    every = max(1, round(0.002 / (clock[1] - clock[0])))
    made |= {
        name: np.interp(clock, clock[::every], [measure(seen, t) for t in clock[::every]])
        for name, measure in (("pushed", _Front(seen)), ("feet", _Feet(seen)))
    }
    return {name: values.astype(np.float32) for name, values in made.items()}


class _Front:
    def __init__(self, seen: Seen) -> None:
        x, y, _ = seen.car.nodes.T
        whole = seen.car.nodes_of(range(len(seen.car.parts)))
        ahead = whole[(x[whole] > x.max() - 1.2) & (np.abs(y[whole]) < STRIPS[-1])]
        self.rows, self.strip = ahead, np.digitize(y[ahead], STRIPS) - 1
        until = np.full(len(x), -np.inf)  # s, when the last element at a node breaks away
        np.maximum.at(until, seen.car.shells, seen.course.gone[:, None])
        until[seen.car.solids] = np.inf
        self.until = until[ahead]
        self.before = self._ends(x[ahead], 0.0)

    def _ends(self, x: np.ndarray, t: float) -> np.ndarray:
        """Of each strip the foremost place that still hangs on the car."""
        ends, held = np.full(len(STRIPS) - 1, -np.inf), self.until > t
        np.maximum.at(ends, self.strip[held], x[held])
        return ends

    def __call__(self, seen: Seen, t: float) -> float:
        ends = self._ends(seen.nodes(t, self.rows)[:, 0], t)
        there = np.isfinite(ends)
        return float((self.before - ends)[there].max())


class _Feet:
    def __init__(self, seen: Seen) -> None:
        _, y, z = seen.car.nodes.T
        sheet = seen.car.nodes_of(seen.car.rows("firewall", "floor"))
        near = (
            (y[sheet] > FEET["y"][0])
            & (y[sheet] < FEET["y"][1])
            & (z[sheet] > FEET["z"][0])
            & (z[sheet] < FEET["z"][1])
        )
        self.seat = seen.car.sensors[SEAT]
        ahead = seen.car.nodes[sheet, 0] > seen.car.nodes[self.seat, 0] + 0.3
        self.rows = np.r_[self.seat, sheet[near & ahead]]

    def __call__(self, seen: Seen, t: float) -> float:
        seat, *sheet = seen.nodes(t, self.rows)[:, 0]
        return float(min(sheet) - seat)
