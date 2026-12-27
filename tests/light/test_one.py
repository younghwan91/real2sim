"""Lamps of a clip with one still window: from shadows on a wall, and from pictures whose lights are known. Nothing is drawn here."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import Assets, Camera, geom, mesh
from real2sim.contract.look import Layers
from real2sim.light import one, rays

BALL = np.array([-0.1, 0.9, 0.38])
WALL = 1.27  # m, its y


def _wall(count: int = 420) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    points = np.stack([rng.uniform(-0.6, 0.7, count), np.full(count, WALL), rng.uniform(0.05, 0.75, count)], -1)
    return points, np.tile([0.0, -1.0, 0.0], (count, 1))


def _ball() -> list[rays.Solid]:
    return [rays.convex(mesh.sphere(0.065, 200).vertices + BALL)]


def _shades(lamps: list, even: float) -> one.Shades:
    """The wall with the ball over the wall without it, under these lamps and even light."""
    points, normals = _wall()
    light = [
        sum(rays.from_lamp(points, normals, x, bodies, 256) * x.radiance[0] for x in lamps) + even
        for bodies in (_ball(), [])
    ]
    return one.Shades(points, normals, 1 - light[0] / light[1], light[1])


def _lamp(azimuth: float, height: float, away: float, half: float, radiance: float):
    way = one._way(np.radians(azimuth), np.radians(height))
    lamp = one.near_lamp(BALL + away * way, half, -way)
    lamp.radiance = [radiance] * 3
    return lamp, way


def test_shadows_on_the_wall_point_to_the_lamps() -> None:
    near, way_near = _lamp(226, -5, 0.7, 0.06, 20.0)
    far, way_far = _lamp(292, 33, 2.0, 0.25, 3.0)
    found = one.shadows(_shades([near, far], 0.08), _ball(), BALL)
    assert len(found) >= 2
    for true, away, lamp in ((way_near, 0.7, found[0]), (way_far, 2.0, found[1])):
        off = [
            np.degrees(np.arccos(np.clip((p - BALL) @ true / np.linalg.norm(p - BALL), -1, 1))) for p, _ in lamp.places
        ]
        metres = [float(np.linalg.norm(p - BALL)) for p, _ in lamp.places]
        nearest = int(np.argmin(np.abs(np.log(np.array(metres) / away))))
        print(
            f"depth {lamp.depth:.2f}; possible at {np.round(metres, 2)} m, true {away}; {off[nearest]:.1f} degrees off there; errors {np.round(lamp.errors, 4)}"
        )
        assert abs(np.log(metres[nearest] / away)) < 0.25
        assert off[nearest] < 3
    print("half a side", round(found[0].places[0][1], 3), "true 0.06")


def test_a_wall_without_shadows_tells_nothing() -> None:
    points, normals = _wall()
    assert one.shadows(one.Shades(points, normals, np.zeros(len(points)), np.ones(len(points))), _ball(), BALL) == []


@pytest.mark.parametrize("seed", [0, 1])
def test_strengths_of_known_lights(seed: int) -> None:
    """Six sources of which two are off; cloth with folds nobody modelled; a wall and a table of unknown paint."""
    rng = np.random.default_rng(seed)
    count, true = 7, np.array([0.0, 14.0, 5.0, 0.0, 0.4, 0.0, 1.0])
    smooth = lambda k, scale: (
        np.abs(rng.normal(0.5, 0.35, (k, 1)) @ rng.uniform(0.2, 1, (1, count)) + rng.uniform(0, 1, (k, count))) * scale
    )
    size = np.array([0.5, 0.03, 0.06, 0.3, 0.3, 0.3, 0.05])
    on_cloth, wall, table = smooth(1200, size), smooth(900, size), smooth(400, size)
    cloth = on_cloth @ true * rng.normal(1, 0.03, 1200)
    cloth[::9] *= 0.3
    open_ = smooth(400, size)
    kept = np.clip(rng.uniform(0.2, 1.4, (400, count)), 0, 1)
    kept[:, -1] = 1
    rows = one.Rows(cloth, on_cloth, [(0.7 * wall @ true, wall), (0.2 * table @ true, table)], (open_ * kept) @ true / (open_ @ true), open_ * kept, open_)  # fmt: skip
    made = one.strengths(rows, np.ones(count, bool))
    share = (on_cloth * (made.radiance - true)).mean(0) / (on_cloth @ true).mean()
    print("off, as shares of the light on the cloth:", share.round(3), "paints", np.round(made.paints, 3), made.errors)
    assert np.abs(share).max() < 0.03
    assert made.paints == pytest.approx([0.7, 0.2], rel=0.05)


def test_the_right_place_wins() -> None:
    """The same picture explained with the true lamp and with one that makes another pattern."""
    rng = np.random.default_rng(5)
    true, wrong, even = (rng.uniform(0.1, 1, (900, 1)) for _ in range(3))
    light = np.hstack([even, true, wrong, 0.1 * even])
    picture = light @ [0.3, 1.0, 0.0, 1.0]
    rows = one.Rows(picture[:500], light[:500], [(0.6 * picture[500:700], light[500:700]), (0.3 * picture[700:800], light[700:800])],
                    np.ones(100), light[800:], light[800:])  # fmt: skip
    scores = [
        one.strengths(rows, np.array(use)).score for use in ([True, True, False, True], [True, False, True, True])
    ]
    print("scores", np.round(scores, 3))
    assert scores[0] < 0.01
    assert scores[1] > 0.1


def test_the_table_goes_on_under_the_thing(tmp_path) -> None:
    """Fibres along the depth of the table, a shadow beside a thing that hides its far half: what is made of it must be the table without
    the thing, fibres included."""
    K = np.array([[768.0, 0, 333], [0, 768.0, 169], [0, 0, 1]])
    camera = Camera(
        (640, 360), K, geom.look_at(np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.45, 0.02])), np.arange(2) / 30
    )
    room = one.scenery(camera, Assets([], tmp_path), camera.size)
    x, y = room.point[..., 0], room.point[..., 1]
    paint = np.stack([c * (1 + 0.25 * x + 0.08 * np.sin(900 * x)) for c in (0.5, 0.25, 0.08)], -1)
    open_ = (0.9 - 0.8 * x - 0.3 * (y - 0.4))[..., None] * np.ones(3)
    hidden = y > 0.42 + 0.1 * x
    share = np.where(hidden, 0.1, np.clip((0.42 + 0.1 * x - y) / 0.03, 0.15, 1))[..., None] * np.ones(3)
    here = (room.owner == rays.SUPPORT) & (y < 0.7) & (np.abs(x) < 0.2)
    room.owner = np.where(here, room.owner, rays.NOTHING)
    picture = np.where(hidden[..., None], 0.4, paint * open_ * share).astype(np.float32)
    now = Layers(np.zeros_like(picture), hidden.astype(np.float32), open_ * share, open_, 0 * open_, 0 * open_)
    made, seen = one.bare_table(picture, now, room, here & ~hidden, camera)
    inner = here & (np.abs(x) < 0.17) & (y < 0.62)
    for name, where in (("seen", inner & seen), ("under the thing", inner & hidden)):
        off = np.abs(made / np.maximum(paint * open_, 1e-6) - 1).max(-1)[where]
        print(
            f"{name}: off by {100 * np.median(off):.1f} % in the median, {100 * np.percentile(off, 95):.1f} % at 95 %"
        )
        assert np.median(off) < 0.03
        assert np.percentile(off, 95) < 0.12
