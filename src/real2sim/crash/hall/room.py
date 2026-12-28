"""The hall as bright and dark pictures on rectangles, with places in the world: what a point on the car sees of it, and so what its paint mirrors.

    panes = banks(hall, to_world, strength)       # the lamps
    light = seen(panes, places, directions)       # (N, 3): what comes along these rays

The lamps are two to four metres from the car, so their mirror images move over it in another way than those of a picture far away.
"""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...contract import Light, geom

FINE = 0.016  # m, a pixel of a bank's picture
FILE = "room.npz"  # in the look's textures: the panes, for whoever asks what the paint mirrors


@dataclass(frozen=True)
class Pane:
    """A picture on a rectangle, as one sees it from the side to which its light goes: first row up, first column left."""

    name: str
    corner: np.ndarray  # (3,) m, world, where the first pixel has its outer corner
    right: np.ndarray  # (3,) m, the whole upper edge
    down: np.ndarray  # (3,) m, the whole side edge
    light: np.ndarray  # (H, W, 3) radiance in scene numbers, not cut at white

    @property
    def front(self) -> np.ndarray:
        way = np.cross(self.down, self.right)
        return way / np.linalg.norm(way)

    def meet(self, places: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,) how far along each ray the front of the rectangle is met, inf for never, and (N, 2) where: shares of `right` and `down`."""
        toward = directions @ self.front
        gap = (self.corner - places) @ self.front
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.where(toward < -1e-9, gap / toward, np.inf)
        at = places + np.where(np.isfinite(far), far, 0)[:, None] * directions - self.corner
        share = np.stack([at @ edge / (edge @ edge) for edge in (self.right, self.down)], -1)
        inside = (far > 0) & (np.abs(share - 0.5) <= 0.5).all(-1)
        return np.where(inside, far, np.inf), share


def seen(panes: Iterable[Pane], places: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """(N, 3) light that comes along rays from `places` (N, 3) in `directions` (N, 3), of the first pane that each one meets; 0 for none."""
    nearest, light = np.full(len(places), np.inf), np.zeros((len(places), 3), np.float32)
    for pane in panes:
        far, share = pane.meet(places, directions)
        hit = far < nearest
        height, width = pane.light.shape[:2]
        column, row = (np.minimum((share[hit] * [width, height]).astype(int), [width - 1, height - 1])).T
        light[hit], nearest[hit] = pane.light[row, column], far[hit]
    return light


def read(name: str) -> dict[str, Any]:
    """The table of a hall that somebody has measured, `<name>.toml` beside this file."""
    return tomllib.loads(Path(__file__).with_name(f"{name}.toml").read_text())


def frame(T_world_obstacle: np.ndarray) -> np.ndarray:
    """(4, 4) numbers of a hall's table -> world. The table counts away from the face of the obstacle, whose own frame has +x into it, and
    its z is the world's: a wall may lean a little."""
    T = np.asarray(T_world_obstacle, float)
    away = -T[:3, 0] * [1.0, 1.0, 0.0]
    away /= np.linalg.norm(away)
    out = np.eye(4)
    out[:3, :3] = np.column_stack([away, np.cross([0.0, 0.0, 1.0], away), [0.0, 0.0, 1.0]])
    out[:3, 3] = T[:3, 3]
    return out


def bank(row: dict[str, Any], lamp: dict[str, Any], T_world_hall: np.ndarray, strength: float) -> Pane:
    """The lamps of one plane, each a bright core in a dimmer reflector."""
    start, lift = np.array(row["start"]), np.radians(row["up"])
    inward = -np.sign(start[1])
    up = np.array([0.0, inward * np.cos(lift), np.sin(lift)])
    along = np.array([1.0, 0.0, 0.0])
    cell = np.array([row["across"], row["row"]])
    many = np.array([row["columns"], row["rows"]])
    pixels = np.maximum(np.round(cell / FINE).astype(int), 4)
    picture = np.tile(_lamp(cell, pixels, row.get("core", lamp["core"]), lamp), (many[1], many[0], 1)) * strength
    # From the car the lamp nearest to the wall is the first one on the right side of the hall and the last one on the left side
    right = -along * inward * cell[0] * many[0]
    first = start + up * cell[1] * (many[1] - 0.5) + along * cell[0] * (-0.5 if inward < 0 else many[0] - 0.5)
    turn = T_world_hall[:3, :3]
    return Pane(row["name"], geom.transform(T_world_hall, first), turn @ right, turn @ (-up * cell[1] * many[1]),
                picture.astype(np.float32))  # fmt: skip


def _lamp(cell: np.ndarray, pixels: np.ndarray, core: Sequence[float], lamp: dict[str, Any]) -> np.ndarray:
    """(h, w, 3) one lamp in the middle of its cell; 1 is the core."""
    share = [(np.arange(n) + 0.5) / n - 0.5 for n in pixels]
    x, y = np.meshgrid(*(s * c for s, c in zip(share, cell)))
    inside = lambda size: (np.abs(x) <= size[0] / 2) & (np.abs(y) <= size[1] / 2)
    return np.where(inside(core), 1.0, np.where(inside(lamp["wing"]), lamp["wing_share"], 0.0))[..., None].repeat(3, -1)


def banks(hall: dict[str, Any], T_world_hall: np.ndarray, strength: float) -> list[Pane]:
    return [bank(row, hall["lamp"], T_world_hall, strength) for row in hall["banks"]]


def panel(lamp: dict[str, Any], T_world_hall: np.ndarray) -> Pane:
    """One even lamp that lies level and shines upwards."""
    (long, wide), turn = lamp["size"], T_world_hall[:3, :3]
    corner = np.array(lamp["middle"]) - [long / 2, wide / 2, 0]
    light = np.full((4, 4, 3), lamp["light"], np.float32)
    return Pane("pit", geom.transform(T_world_hall, corner), turn @ [0, wide, 0], turn @ [long, 0, 0], light)


def as_light(pane: Pane) -> tuple[Light, np.ndarray]:
    """The pane as a lamp of a look, and its picture: a factor on the radiance. A lamp's columns count the way its back sees them."""
    size = [float(np.linalg.norm(edge)) for edge in (pane.right, pane.down)]
    x, y = -pane.right / size[0], -pane.down / size[1]
    peak = float(pane.light.max())
    turn = geom.mat_to_quat(np.stack([x, y, np.cross(x, y)], -1))
    middle = pane.corner + (pane.right + pane.down) / 2
    light = Light("area", [peak] * 3, middle.tolist(), turn.tolist(), size, f"{pane.name}.npy")
    return light, pane.light[:, ::-1] / peak


def store(panes: Iterable[Pane], path: Path) -> None:
    fields = ("corner", "right", "down", "light")
    np.savez_compressed(path, **{f"{p.name}/{f}": np.asarray(getattr(p, f), np.float32) for p in panes for f in fields})


def load(path: Path) -> list[Pane]:
    with np.load(path) as arrays:
        names = dict.fromkeys(key.partition("/")[0] for key in arrays.files)
        return [Pane(n, *(arrays[f"{n}/{f}"] for f in ("corner", "right", "down", "light"))) for n in names]
