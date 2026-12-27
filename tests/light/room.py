"""A room whose lamps are known: three blocks on a table before a wall, standing in one picture and lying in the other. All
light comes from rays, without a renderer, so nothing bounces."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from real2sim.contract import Light, geom, mesh
from real2sim.light import rays

TARGET = np.array([0.0, 0.4, 0.0])
EYE = np.array([0.0, 0.0, 0.24])
SIZE = (0.015, 0.025, 0.075)
DISTANCE = 1.5
WALL_LIGHT = np.array([0.5, 0.48, 0.52])
PAINTS = np.array([[0.7, 0.1, 0.05], [0.1, 0.4, 0.15], [0.1, 0.2, 0.6]])


def lamp(azimuth: float, height: float, wide: float, high: float, radiance: tuple[float, ...]) -> Light:
    """Angles in degrees, `wide` and `high` are halves."""
    place = np.radians([azimuth, height, wide, high])
    return replace(rays.lamp(place, TARGET, DISTANCE), radiance=list(radiance))


@dataclass
class Room:
    lamps: list[Light] = field(
        default_factory=lambda: [lamp(200, 20, 11, 6, (18.0,) * 3), lamp(320, 32, 7, 5, (30.0,) * 3)]
    )
    sky: float = 0.05
    varnish: float = 1.5

    def __post_init__(self) -> None:
        block = rays.convex(mesh.box(SIZE).vertices)
        turned = geom.rotvec_to_quat(np.array([0, np.pi / 2, 0]))
        wall = np.array([[x, 0.68, z] for x in (-1.5, 1.5) for z in (0.0, 1.5)])
        self.wall = replace(rays.sheet(wall, TARGET), radiance=WALL_LIGHT.tolist())
        self.scenery = [rays.convex(wall)]
        standing = [block.moved(np.array([x, 0.4, SIZE[2] / 2]), np.array([1.0, 0, 0, 0])) for x in (-0.08, 0.0, 0.08)]
        lying = [block.moved(np.array([x, 0.4, SIZE[0] / 2]), turned) for x in (-0.14, 0.0, 0.14)]
        self.things = [standing, lying]
        self.pictures = [[*bodies, *self.scenery] for bodies in self.things]

    def light(self, points: np.ndarray, normals: np.ndarray, bodies: list[rays.Solid], count: int = 200) -> np.ndarray:
        """(P, 3) over pi."""
        lamps = [*self.lamps, self.wall]
        direct = sum(rays.from_lamp(points, normals, x, bodies, count)[:, None] * x.radiance for x in lamps)
        return direct + self.sky * rays.from_sky(points, normals, bodies, count)[:, None]


def table_points(count: int, bodies: list[list[rays.Solid]], rng: np.random.Generator) -> np.ndarray:
    """(P, 3) places on the table that no block stands on or lies on."""
    points = np.column_stack(
        [rng.uniform(-0.32, 0.32, 3 * count), rng.uniform(0.28, 0.62, 3 * count), np.zeros(3 * count)]
    )
    free = np.ones(len(points), bool)
    for body in (b for picture in bodies for b in picture):
        free &= ((points + [0, 0, 1e-3]) @ body.normals.T > body.offsets).any(1)
    return points[free][:count]
