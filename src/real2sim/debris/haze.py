"""What a camera sees of smoke: the light that it turns towards the camera along every line of sight, and how much it covers of what lies behind.

The lamps are those of the hall, as far as nothing solid stands between them and the smoke. It is thin, so light is turned once at most, and what the smoke
takes of the lamps' own light is left out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..contract import Camera, Light, Structure, geom, look
from .air import Grid

FINE, ROUGH = 2, 4  # pixels of the camera to one of the haze, and to one line of sight
DEEP = 0.03  # m between two places on a line of sight
SHADOW = 0.02  # m between two on the way to a lamp: half a cell, or light slips through what is thin
LAMP = 2.3, (3, 2)  # m that one place on a lamp stands for, and how many there are at most across and up
NONE = 1e-4  # g/m3: a metre of it covers a five-thousandth


@dataclass(frozen=True)
class Spread:
    """Places spread evenly over the shells of a structure, so that they can be found again when it has bent."""

    nodes: np.ndarray  # (P, 4)
    shares: np.ndarray  # (P, 4)
    of: np.ndarray  # (P,) the shell on which a place lies

    @classmethod
    def over(cls, structure: Structure, apart: float, keep: np.ndarray, shapes: Sequence[np.ndarray] = ()) -> Spread:
        """`keep`: (F,) bool, which shells; no two places are farther `apart`, m. `shapes`: places (N, 3) of the nodes at other times, for what is folded at
        rest."""
        rows, wide = np.flatnonzero(keep), 0.0
        shells = structure.shells[rows]
        for x in (structure.nodes, *shapes):
            a, b, c, d = (x[shells[:, k]] for k in range(4))
            for one, other in (((a, b), (d, c)), ((b, c), (a, d))):
                wide = np.maximum(wide, np.maximum(*(np.linalg.norm(q - p, axis=1) for p, q in (one, other))))
        count, nodes, shares, of = np.clip(np.ceil(wide / apart), 1, 64).astype(int), [], [], []
        for n in np.unique(count):
            u, v = (k.ravel() for k in np.meshgrid(*[(np.arange(n) + 0.5) / n] * 2))
            each = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1).astype(np.float32)
            its = shells[count == n]
            nodes.append(np.repeat(its, len(each), 0))
            shares.append(np.tile(each, (len(its), 1)))
            of.append(np.repeat(rows[count == n], len(each)))
        return cls(*map(np.concatenate, (nodes, shares, of)))

    def at(self, x: np.ndarray) -> np.ndarray:
        """(P, 3) float32, for places (N, 3) of the nodes."""
        return sum(self.shares[:, k : k + 1] * x[self.nodes[:, k]] for k in range(4))


@dataclass
class Eye:
    """A part of a camera's picture, `box` [x0, y0, x1, y1] px, with sides that `ROUGH` divides."""

    camera: Camera
    box: tuple[int, int, int, int]

    def __post_init__(self) -> None:
        x0, y0, x1, y1 = self.box
        self.fine, self.rough = ((y1 - y0) // FINE, (x1 - x0) // FINE), ((y1 - y0) // ROUGH, (x1 - x0) // ROUGH)
        v, u = np.indices(self.rough)
        px = np.stack([x0 + (u + 0.5) * ROUGH, y0 + (v + 0.5) * ROUGH], -1)
        K = self.camera.K
        xy = np.stack([(px[..., 0] - K[0, 2]) / K[0, 0], (px[..., 1] - K[1, 2]) / K[1, 1]], -1)
        xy = geom.undistort(xy, self.camera.dist) if np.any(self.camera.dist) else xy
        self.T = self.camera.T()
        self.ways = (
            np.concatenate([xy, np.ones((*self.rough, 1))], -1) @ self.T[:3, :3].T
        )  # one metre along the camera's axis

    def depth(self, places: np.ndarray) -> np.ndarray:
        """(H, W) m along the camera's axis to the nearest of these places, for every pixel; inf where there is none. Gaps of up to two pixels between
        them are closed."""
        px, z = self.camera.project(places)
        x0, y0, x1, y1 = self.box
        its = np.floor(px - (x0, y0))
        seen = np.isfinite(px).all(1) & (z > 0.1) & (its >= 0).all(1) & (its < (x1 - x0, y1 - y0)).all(1)
        made = np.full((y1 - y0, x1 - x0), np.inf, np.float32)
        at = its[seen].astype(int)
        np.minimum.at(made, (at[:, 1], at[:, 0]), z[seen].astype(np.float32))
        return ndimage.grey_opening(made, 3)


def seen(
    eye: Eye,
    grid: Grid,
    R: np.ndarray,
    shift: np.ndarray,
    smoke: np.ndarray,
    light: np.ndarray,
    m2_g: float,
    depth: np.ndarray,
    soft: float = 0.0,
) -> np.ndarray:
    """(h, w, 4) float32: light and cover. The grid stands at `R`, `shift` in the world; `smoke`: (X, Y, Z) g/m3; `light`: (3, X, Y, Z) as from `lit`;
    `depth`: (H, W) m along the camera's axis, as from `Eye.depth`, behind which nothing is seen; `soft`: px, how wide the lens spreads an outline."""
    full = np.nonzero(smoke > NONE)
    if not len(full[0]):
        return np.zeros((*eye.fine, 4), np.float32)
    corners = (
        np.stack([np.array([f.min(), f.max() + 1])[k] for f, k in zip(full, np.indices((2, 2, 2)).reshape(3, -1))], 1)
        * grid.cell
        + grid.low
    )
    z = (corners @ R.T + shift - eye.T[:3, 3]) @ eye.T[:3, 2]
    near, far = max(z.min(), 0.1), z.max()
    planes = near + (np.arange(int(np.ceil((far - near) / DEEP))) + 0.5) * DEEP
    x = eye.T[:3, 3] + planes[:, None, None, None] * eye.ways  # (Z, h, w, 3)
    at = np.moveaxis(((x - shift) @ R - grid.low) / grid.cell - 0.5, -1, 0)
    fetch = lambda what: ndimage.map_coordinates(what, at, order=1, mode="constant", cval=0.0, prefilter=False)
    thick = fetch(smoke) * np.float32(m2_g * DEEP) * np.linalg.norm(eye.ways, axis=-1)
    clear = np.exp(-np.concatenate([0 * thick[:1], np.cumsum(thick, 0)]))
    turned = [np.concatenate([0 * thick[:1], np.cumsum((clear[:-1] - clear[1:]) * fetch(its), 0)]) for its in light]
    v, u = np.indices(depth.shape)
    stop = np.clip((np.minimum(depth, far) - near) / DEEP, 0, len(planes))
    where = np.stack([stop, (v + 0.5) / ROUGH - 0.5, (u + 0.5) / ROUGH - 0.5])
    at_all = [
        ndimage.map_coordinates(its, where, order=1, mode="nearest", prefilter=False) for its in (*turned, 1 - clear)
    ]
    made = look.blur(np.stack(at_all, -1), soft)
    return made.reshape(eye.fine[0], FINE, eye.fine[1], FINE, 4).mean(
        (1, 3), dtype=np.float32
    )  # an outline goes through


def lit(
    grid: Grid,
    R: np.ndarray,
    shift: np.ndarray,
    solid: np.ndarray,
    smoke: np.ndarray,
    lamps: list[Light],
    textures: Path | None,
    eye: np.ndarray,
    ahead: float,
    thrown_back: float,
) -> np.ndarray:
    """(3, X, Y, Z) the light that smoke in each cell turns towards `eye`, a place in the world, for as much as it covers. `ahead`: the mean cosine of the
    turn; `thrown_back`: the share of a lamp's light that gets into its shadow. Every second cell is asked, where there is smoke, and what is `solid` neither
    lets light through nor has any to give."""
    some = tuple(slice(None, None, 2) for _ in range(3))
    asked = (ndimage.maximum_filter(smoke, 3)[some] > NONE) & ~solid[some]
    x = (np.moveaxis(grid.middles()[(slice(None), *some)], 0, -1)[asked]) @ R.T + shift
    gives = np.zeros((len(x), 3))
    for lamp in lamps:
        if lamp.kind == "world":
            gives += np.asarray(lamp.radiance, float)
        elif lamp.kind == "area":
            for place, radiance, area in _parts(lamp, textures):
                way = x - place
                far = np.linalg.norm(way, axis=1)
                way /= far[:, None]
                down = np.maximum(way @ -geom.quat_to_mat(np.asarray(lamp.quat, float))[:, 2], 0)
                to_eye = eye - x
                cosine = (way * to_eye).sum(1) / np.linalg.norm(to_eye, axis=1)
                turns = (1 - ahead**2) / (4 * np.pi * (1 + ahead**2 - 2 * ahead * cosine) ** 1.5)
                gives += (
                    down * area / far**2 * turns * np.maximum(_free(grid, R, shift, solid, x, place), thrown_back)
                )[:, None] * radiance
    made = np.zeros((3, *asked.shape), np.float32)
    made[:, asked] = gives.T
    back = np.indices(grid.cells) / 2
    between = lambda its: ndimage.map_coordinates(its, back, order=1, mode="nearest", prefilter=False)
    return np.stack([between(its) for its in made]) / np.maximum(between(asked.astype(np.float32)), 1e-3)


def _parts(lamp: Light, textures: Path | None) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Middles of the parts of a lamp, their radiance and how large they are, m2."""
    wide, high = lamp.size
    turn = geom.quat_to_mat(np.asarray(lamp.quat, float))
    across, up = (int(np.clip(np.ceil(its / LAMP[0]), 1, most)) for its, most in zip((wide, high), LAMP[1]))
    picture = np.load(Path(textures) / lamp.picture) if lamp.picture else np.ones((up, across, 3))
    rows, columns = np.array_split(np.arange(len(picture)), up), np.array_split(np.arange(picture.shape[1]), across)
    made = []
    for j, row in enumerate(rows):  # from +y of the lamp to -y
        for k, column in enumerate(columns):
            own = np.array([((k + 0.5) / across - 0.5) * wide, (0.5 - (j + 0.5) / up) * high, 0.0])
            factor = picture[np.ix_(row, column)].reshape(-1, picture.shape[2]).mean(0)
            made.append(
                (
                    np.asarray(lamp.pos, float) + turn @ own,
                    np.asarray(lamp.radiance, float) * factor,
                    wide * high / up / across,
                )
            )
    return made


def _free(
    grid: Grid, R: np.ndarray, shift: np.ndarray, solid: np.ndarray, x: np.ndarray, lamp: np.ndarray
) -> np.ndarray:
    """(N,) 1 where nothing solid of the grid stands between a place and a lamp."""
    here, there = (x - shift) @ R, (lamp - shift) @ R
    way = there - here
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    size = np.array(grid.cells) * grid.cell
    rims = np.where(way > 0, grid.low + size - here, here - grid.low)
    leaves = (rims / np.maximum(np.abs(way), 1e-9)).min(1)
    free = np.ones(len(x), bool)
    for far in np.arange(SHADOW, max(leaves.max(initial=0), 0), SHADOW):
        its = np.flatnonzero(free & (far < leaves))
        if not len(its):
            break
        cell = np.clip(((here[its] + far * way[its] - grid.low) / grid.cell).astype(int), 0, np.array(grid.cells) - 1)
        free[its[solid[tuple(cell.T)]]] = False
    return free.astype(float)
