# ruff: noqa: RUF009 - the field helpers return dataclasses.field(...), which the rule does not see through
"""What the modules of the lab hand to each other."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ...contract.artifacts import TYPES, Artifact, _array, _arrays, _exists, _file, _increasing, _shape


@dataclass
class Setting:
    """What one can change on the page."""

    speed_mps: float
    overlap: float  # share of the car's width that is hit; of a pole where it stands, 0 the middle of the car and 1 its left side
    obstacle: str  # wall | pole | block
    thickness: float = 1.0  # of the sheets of the front rails, times what it is
    kg: float = 0.0  # of the car with its load
    askew: float = 0.0  # rad, by how much its way is turned to its left from where it points


@dataclass
class Planned:
    """A crash to compute."""

    name: str
    setting: Setting
    use: str  # learn | check | real: a real car was crashed like this
    why: str
    end_s: float
    usd: float
    core_hours: float
    unknown: float  # what is then left unknown of the page's settings, 0 to 1
    test: str = ""  # the number that a real crash like this has at NHTSA


@dataclass
class Plan(Artifact):
    TYPE: ClassVar[str] = "plan"
    runs: list[Planned] = field(default_factory=list)

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        return [Planned(**{**one, "setting": Setting(**one["setting"])}) for one in value] if name == "runs" else value


@dataclass
class Digest(Artifact):
    """One computed crash in the small form that all of them together are worked with, see digest.py."""

    TYPE: ClassVar[str] = "digest"
    rows: np.ndarray = _array(default=None)  # (V,) int32, rows of `Structure.nodes`: those of all that can be seen
    t: np.ndarray = _array(default=None)  # (M,) s, the first is 0, the first touch
    way: np.ndarray = _array(default=None)  # (M,) m, how far the cabin has gone since then
    cabin: np.ndarray = _array(default=None)  # (M, 4, 4) from the cabin's frame to the page's, see `digest.level`
    move: np.ndarray = _array(default=None)  # (M, V, 3) int16, from rest in the cabin's frame, in the contract's `STEP`
    strain: np.ndarray = _array(default=None)  # (M, V) uint8, 255 is 1.0
    curves: dict[str, np.ndarray] = _arrays()  # see `measure.curves`; (T,) float32 at `digest.HZ` from the touch on
    gone: dict[str, np.ndarray] = _arrays()  # "face": rows of `Structure.shells`, "way": m at which each broke away
    stop: int = 0  # the row in which the cabin stands still, or the last one
    setting: Setting | None = None
    engine: str = ""
    terms: str = ""

    @property
    def goes_on(self) -> bool:
        """It slid past the obstacle, and nothing stopped it."""
        return self.stop == len(self.t) - 1

    @property
    def made_up(self) -> bool:
        return self.engine.startswith("mock@")

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        return Setting(**value) if name == "setting" and value else value

    def check(self) -> list[str]:
        p: list[str] = []
        if _increasing(p, "t", self.t) and _shape(p, "way", self.way, len(self.t)):
            _shape(p, "move", self.move, len(self.t), len(self.rows), 3)
            _shape(p, "strain", self.strain, len(self.t), len(self.rows))
            _shape(p, "cabin", self.cabin, len(self.t), 4, 4)
            if np.any(np.diff(self.way[: self.stop + 1]) <= 0):
                p.append("the cabin's way must grow until it stands still")
        return p


@dataclass
class Library(Artifact):
    """All computed crashes of one car in one small form: patches of its surface, and how their knots go in every run."""

    TYPE: ClassVar[str] = "library"
    rows: np.ndarray = _array(default=None)  # as in `patches.Patches`, whose vertices are those of `drawn.drawn`
    rest: np.ndarray = _array(default=None)
    count: np.ndarray = _array(default=None)
    knots: np.ndarray = _array(default=None)
    weight: np.ndarray = _array(default=None)
    piece: np.ndarray = _array(default=None)  # (C,) int32, in which file of the page a patch is
    open: np.ndarray = _array(default=None)  # (2, V) uint8, see light.py; in the order of `drawn.drawn`
    moves: dict[str, np.ndarray] = _arrays()  # run -> (M, K, 4) int16, its knots at the rows of its digest
    tables: dict[str, np.ndarray] = _arrays()  # "<run>/t", "/way", "/cabin" by its rows, and its curves
    gone: dict[str, np.ndarray] = (
        _arrays()
    )  # "<run>/face": rows of `Drawn.faces`, "<run>/way": m at which each broke away, growing
    # name, setting, stop, how far the patches are from the engine in m, engine, terms
    runs: list[dict] = field(default_factory=list)
    errors: dict = field(default_factory=dict)  # see score.py


@dataclass
class Page(Artifact):
    """A page as files. Any server can hand them out, `python -m real2sim.crash.lab` shows them on this computer."""

    TYPE: ClassVar[str] = "page"
    folder: Path = _file()

    def check(self) -> list[str]:
        p: list[str] = []
        _exists(p, "folder", self.folder)
        return p


TYPES |= {kind.TYPE: kind for kind in (Plan, Digest, Library, Page)}
