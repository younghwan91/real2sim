"""One round of `light.fit` on pictures made by rays, without a renderer: three blocks and a rod before a wall."""

from dataclasses import replace

import numpy as np
import pytest
from room import EYE, PAINTS, SIZE, TARGET, WALL_LIGHT, Room

from real2sim.contract import Appearance, Asset, Assets, Camera, CameraProfile, Light, Material, Shape, geom, mesh
from real2sim.contract.look import Layers
from real2sim.light import fit, rays, solve

GRID, WOOD, PINE = (192, 108), np.array([0.4, 0.2, 0.08]), np.array([0.6, 0.42, 0.2])
ROD = rays.convex(mesh.box((0.12, 0.012, 0.012)).vertices).moved(np.array([0.0, 0.33, 0.05]), np.array([1.0, 0, 0, 0]))
NAMES = ["red", "green", "blue", "rod", "wall"]


@pytest.fixture(scope="module")
def relit() -> Appearance:
    """What a round makes of a look whose lamps are right and whose rod is a third too dark."""
    room = Room()
    K = np.array([[1.2 * GRID[0], 0, GRID[0] / 2], [0, 1.2 * GRID[0], GRID[1] / 2], [0, 0, 1.0]])
    camera = Camera(GRID, K, geom.look_at(EYE, TARGET + [0, 0, 0.03]), np.array([0.0]))
    paints = np.array([*PAINTS, PINE, [0, 0, 0]])
    lamps = [Light("world", [room.sky] * 3), *room.lamps]
    views = [_view(room, camera, bodies, lamps, paints) for bodies in ([*x, ROD] for x in room.things)]
    empty = _view(room, camera, [], lamps, paints)
    items = [Asset(n, "dynamic", [Shape("box", list(SIZE))], None, 1e-6, [1e-6] * 3) for n in NAMES[:3]]
    items += [Asset("rod", "driver", [], None, 1e-6, [1e-6] * 3), Asset("wall", "background", [], None, 0.0, [0.0] * 3)]
    materials = {n: Material(p.tolist()) for n, p in zip(NAMES, paints)}
    materials |= {
        "rod": Material((PINE * 0.67).tolist()),
        "wall": Material(WALL_LIGHT.tolist()),
        "support": Material(WOOD.tolist()),
    }
    look = Appearance(materials, lamps, CameraProfile())
    bench = fit.Bench(None, None, camera, Assets(items), None, [], [], 1.0, TARGET)
    return fit.relight(bench, look, [*views, empty])[0]


def _view(room: Room, camera: Camera, bodies: list[rays.Solid], lamps: list[Light], paints: np.ndarray) -> solve.View:
    """`bodies`: the blocks, then the rod. The drawing has the rod as dark as the look says, the picture as it is."""
    things = {name: [body] for name, body in zip(NAMES, bodies)} | {"wall": room.scenery}
    seen = rays.look(camera, GRID, things, NAMES)
    at, solids = (seen.point.reshape(-1, 3), seen.normal.reshape(-1, 3)), [*bodies, *room.scenery]
    each = [rays.from_sky(*at, solids, 32), *(rays.from_lamp(*at, x, solids, 32) for x in (*lamps[1:], room.wall))]
    light = [np.repeat(x.reshape(*GRID[::-1], 1), 3, -1) for x in each]
    light[-1] = light[-1] * WALL_LIGHT
    thing = (seen.owner >= 0) & (seen.owner < len(NAMES) - 1)
    paint, none = np.where(thing[..., None], paints[seen.owner], WOOD), np.zeros((*GRID[::-1], 3))
    strength = [*(np.array(x.radiance) for x in lamps), np.ones(3)]
    made = np.where((seen.owner == 3)[..., None], 0.67, 1.0) * np.where(thing[..., None], paint, 0)
    painted = [Layers(made * x, thing.astype(float), x, x, none, none) for x in light]
    black = [replace(x, color=none) for x in painted]
    real = paint * sum(x * s for x, s in zip(light, strength))
    return solve.View(real, seen, things, painted, black, seen.inside(2))


def test_a_rod_without_a_photograph_gets_its_paint_from_the_lamps(relit):
    """Lamps and paints share one factor that no picture tells, so it is taken from the table."""
    rod, table = (relit.materials[n].base_color / paint for n, paint in (("rod", PINE), ("support", WOOD)))
    np.testing.assert_allclose(rod, table, rtol=0.05)
