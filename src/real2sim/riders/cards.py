"""Cards of the engine's own format in SI units, and the numbers by which they call each other."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence

import numpy as np


def reals(*values: float) -> str:
    return "".join(f"{value:20.10g}" for value in values)


def whole(*values: int) -> str:
    return "".join(f"{int(value):10d}" for value in values)


def _tens(numbers: Iterable[int]) -> list[str]:
    numbers = [int(n) for n in numbers]
    return [whole(*numbers[at : at + 10]) for at in range(0, len(numbers), 10)]


BLANK = " " * 10


class Deck:
    def __init__(self, name: str):
        units = f"{'kg':>20}{'m':>20}{'s':>20}"
        self.text = ["#RADIOSS STARTER", "/BEGIN", name, whole(2026, 0), units, units]
        self.places: list[np.ndarray] = []
        self.names: dict[int, str] = {}
        self.elements: dict[int, range] = {}  # part -> the numbers of its elements
        self.bodies: dict[int, int] = {}  # main node -> its rigid body
        self._count = itertools.count(1)
        self._nodes = self._elements = 0

    def add(self, keyword: str, title: str, *lines: str) -> int:
        number = next(self._count)
        self.names[number] = title
        self.text += [f"{keyword}/{number}", title, *lines]
        return number

    def write(self) -> str:
        x = np.concatenate(self.places)
        table = [whole(k) + reals(*row) for k, row in enumerate(x, 1)]
        return "\n".join([*self.text[:6], "/NODE", *table, *self.text[6:], "/END"]) + "\n"

    # The mesh

    def nodes(self, x: np.ndarray) -> np.ndarray:
        """Their numbers."""
        x = np.atleast_2d(np.asarray(x, float))
        self.places.append(x)
        self._nodes += len(x)
        return np.arange(self._nodes - len(x) + 1, self._nodes + 1)

    def part(self, title: str, prop: int, material: int, corners: np.ndarray) -> int:
        """Triangles, quadrilaterals or springs by how many corners a row has."""
        number = self.add("/PART", title, whole(prop, material))
        kind = {2: "SPRING", 3: "SH3N", 4: "SHELL"}[corners.shape[1]]
        its = self.elements[number] = range(self._elements + 1, self._elements + 1 + len(corners))
        self._elements += len(corners)
        self.text += [f"/{kind}/{number}", *(whole(k, *row) for k, row in zip(its, corners))]
        return number

    def node_group(self, title: str, nodes: Iterable[int]) -> int:
        return self.add("/GRNOD/NODE", title, *_tens(nodes))

    def surface(self, title: str, parts: Iterable[int]) -> int:
        return self.add("/SURF/PART", title, *_tens(parts))

    def reference(self, part: int, nodes: np.ndarray, x: np.ndarray) -> None:
        """The unloaded shape of a part whose elements begin in another one."""
        self.text += [f"/XREF/{part}", self.names[part], whole(100)]
        self.text += [whole(n) + reals(*row) for n, row in zip(nodes, x, strict=True)]

    # What moves things

    def curve(self, title: str, x: Sequence[float], y: Sequence[float]) -> int:
        return self.add("/FUNCT", title, *(reals(a, b) for a, b in zip(x, y, strict=True)))

    def rigid(self, title: str, nodes: Iterable[int], centre: np.ndarray, kg: float, inertia: np.ndarray) -> int:
        """The number of its main node, which lies in the centre of mass. The mass and inertia (3, 3) are all that it has."""
        [main], J = self.nodes(centre), np.asarray(inertia, float)
        group = self.node_group(title, nodes)
        self.bodies[int(main)] = self.add(
            "/RBODY", title,
            whole(main, 0, 0, 0) + reals(kg) + whole(group, 0, 3, 0),
            reals(J[0, 0], J[1, 1], J[2, 2]), reals(J[0, 1], J[1, 2], J[0, 2]), whole(0, 0, 0),
        )  # fmt: skip
        return int(main)

    def push(self, kind: str, title: str, way: str, curve: int, group: int) -> None:
        """An imposed motion, `kind` IMPVEL or IMPDISP, `way` X, Y, Z or XX, YY, ZZ."""
        self.add(f"/{kind}", title, whole(curve) + f"{way:>10}" + whole(0, 0, group, 0, 0), reals(1, 1, 0, 1e30))

    def start(self, title: str, velocity: Sequence[float], group: int) -> None:
        self.add("/INIVEL/TRA", title, reals(*velocity) + whole(group, 0), reals(0) + whole(0))

    def gravity(self, group: int) -> None:
        one = self.curve("always", [0, 1], [1, 1])
        self.add("/GRAV", "gravity", whole(one) + f"{'Z':>10}" + whole(0, 0, group) + BLANK + reals(1, -9.81))

    def sensor(self, title: str, at: float) -> int:
        return self.add("/SENSOR/TIME", title, reals(at), reals(1e30))

    def history(self, kind: str, title: str, values: str, things: Iterable[int]) -> None:
        if not (things := list(things)):  # the engine would write a group of nothing
            return
        alone = {
            "SPRING": lambda thing: whole(thing),
            "NODE": lambda thing: whole(thing, 0),
        }  # one in a line; a node with its axes
        lines = [alone[kind](thing) for thing in things] if kind in alone else _tens(things)
        self.add(f"/TH/{kind}", title, f"{values:<10}", *lines)

    def wall(self, title: str, at: Sequence[float], normal: Sequence[float], curve: int, group: int) -> None:
        """An endless one that keeps these nodes, and no others, on the side to which `normal` points. It goes along x, y or z as the curve says, in m."""
        [main] = self.nodes(at)
        way = "XYZ"[int(np.argmax(np.abs(normal)))]
        self.add(
            "/RWALL/PLANE", title, whole(main, 0, group, 0, 0), reals(1.0) + " " * 20 + reals(0),
            reals(1.0, 0, 0, 0), reals(*(np.asarray(at) + normal)),
        )  # fmt: skip
        self.push("IMPDISP", title, way, curve, self.node_group(title, [main]))
