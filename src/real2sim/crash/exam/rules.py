"""The tables of `gates-crash.toml` that are no lines: `clip`, what the numbers of its lines need to know, and `fit`. The file's sha256 covers them, so
nobody can move an interval or a filter after a result."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields

from ...evaluate import gates

FILE = "gates-crash.toml"


@dataclass(frozen=True)
class Rules:
    trigger_picture: int  # counted from 1
    second_kmh: float
    second_later_s: float
    pulse_s: tuple[float, float]
    late_s: float
    folded_s: tuple[float, float]
    bonnet_s: tuple[float, ...]
    touch_sigma_s: float
    speed_class: float
    force_class: float
    quiet_n: float
    six_y_m: tuple[float, ...]
    six_m: tuple[float, ...]
    six_z_m: tuple[float, float]
    most_m: float

    @classmethod
    def read(cls, file: str = FILE) -> Rules:
        table = gates.rules(file)
        return cls(**{f.name: tuple(v) if isinstance(v := table[f.name], list) else v for f in fields(cls)})


def fit(file: str = FILE) -> dict:
    """What a course with fitted steel may do, and what it then proves of every line."""
    return tomllib.loads((gates.FOLDER / file).read_text())["fit"]


def admitted(file: str = FILE) -> dict:
    """What the sealed film has to show before anything is computed for it."""
    return tomllib.loads((gates.FOLDER / file).read_text())["admitted"]


def made(file: str = FILE) -> dict:
    """How much energy a run may make and still be a course."""
    return tomllib.loads((gates.FOLDER / file).read_text())["made"]


def beside_b(file: str = FILE) -> str:
    """What has to be said wherever a course with fitted steel is shown."""
    return tomllib.loads((gates.FOLDER / file).read_text())["beside_b"]["says"]


def every_line(file: str = FILE) -> list[dict]:
    """The lines of the first test, whichever of their sets are asked for."""
    return [line for name in ("film", "crash", "lab", "run") for line in gates.lines(file, name)]
