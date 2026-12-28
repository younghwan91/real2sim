"""What people ask about a crash, read off a computed one the way the laboratory measures it on the car.

shorter   m, how far the front is pushed in where it is most: the front end of the outline seen from above, in strips across the car. The
          laboratory's "total length at centerline", and its crush profile C1 to C6 beside it
feet      m, from the front of the driver's seat rail to the sheet in front of the feet, at its nearest place: "foot rest to X"
decel     m/s^2, of the cabin, filtered as crash tests are (CFC 60)
force     N, on the obstacle, filtered alike
ahead     m, how far the cabin has gone since the first touch
speed     m/s, of the cabin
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
CFC = 60
RISE = 2.0775  # SAE J211: the filter's own frequency over its class


def curves(seen: Seen, clock: np.ndarray, way: np.ndarray, speed: np.ndarray) -> dict[str, np.ndarray]:
    hz = round(1 / (clock[1] - clock[0]))
    signals = seen.course.signals
    felt = [signals[name] for sensor in SENSORS if (name := f"accel:{sensor}:x") in signals]
    decel = -np.mean([np.interp(clock, *one) for one in felt], 0) if felt else -np.gradient(speed, clock)
    made = {"ahead": way, "speed": speed, "decel": filtered(decel, hz)}
    if "wall_force_x" in signals:
        made["force"] = filtered(np.interp(clock, *signals["wall_force_x"]), hz)
    every = max(1, hz // 500)
    made |= {
        name: np.interp(clock, clock[::every], [measure(seen, t) for t in clock[::every]])
        for name, measure in (("shorter", _Front(seen)), ("feet", _Feet(seen)))
    }
    return {name: values.astype(np.float32) for name, values in made.items()}


def filtered(values: np.ndarray, hz: float) -> np.ndarray:
    from scipy.signal import butter, filtfilt

    return filtfilt(*butter(2, CFC * RISE, fs=hz), values)


class _Front:
    def __init__(self, seen: Seen) -> None:
        x, y, _ = seen.car.nodes.T
        whole = seen.car.nodes_of(range(len(seen.car.parts)))
        ahead = whole[(x[whole] > x.max() - 1.2) & (np.abs(y[whole]) < STRIPS[-1])]
        self.rows, self.strip = ahead, np.digitize(y[ahead], STRIPS) - 1
        self.before = self._ends(x[ahead])

    def _ends(self, x: np.ndarray) -> np.ndarray:
        ends = np.full(len(STRIPS) - 1, -np.inf)
        np.maximum.at(ends, self.strip, x)
        return ends

    def __call__(self, seen: Seen, t: float) -> float:
        return float((self.before - self._ends(seen.nodes(t, self.rows)[:, 0])).max())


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
