"""Two bags that blow in a cabin of plates with one open window, before a camera."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Camera, Course, Light, Part, Refused, Skin, Structure, geom
from real2sim.debris import smoke
from real2sim.debris.numbers import Smoke

END, KG_S = 0.030, 0.1


def _sheets(places: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Corners, four to a sheet, and which sheet a face is: middle and widths, one of them 0."""
    x, faces = [], []
    for k, (middle, wide) in enumerate(places):
        u, v = (axis for axis in range(3) if wide[axis])
        corners = np.tile(np.array(middle, float), (4, 1))
        corners[:, u] += np.array([-0.5, 0.5, 0.5, -0.5]) * wide[u]
        corners[:, v] += np.array([-0.5, -0.5, 0.5, 0.5]) * wide[v]
        x.append(corners)
        faces.append(np.arange(4) + 4 * k)
    return np.concatenate(x).astype(np.float32), np.array(faces, np.int32), np.arange(len(places))


def _still(x: np.ndarray, faces: int) -> Course:
    t = np.array([-0.01, 0.0, 0.02, 0.05])
    return Course(
        t=t,
        x0=x,
        move=np.zeros((4, len(x), 3), np.int16),
        strain=np.zeros((1, faces), np.uint8),
        t_strain=np.zeros(1),
        gone=np.full(faces, np.inf, np.float32),
        engine="mock@1",
    )


@pytest.fixture(scope="module")
def scene() -> tuple:
    walls = {
        "floor": ((-2.0, 0, 0.4), (2, 1.4, 0)), "roof": ((-2.0, 0, 1.4), (2, 1.4, 0)), "front": ((-1.0, 0, 0.9), (0, 1.4, 1)),
        "rear": ((-3.0, 0, 0.9), (0, 1.4, 1)), "left": ((-2.0, 0.7, 0.9), (2, 0, 1)), "door": ((-2.0, -0.7, 0.65), (2, 0, 0.5)),
        "doorfrontwindow": ((-2.0, -0.7, 1.15), (2, 0, 0.5)),
    }  # fmt: skip
    x, faces, part = _sheets(list(walls.values()))
    car = Structure(
        nodes=x, node_ids=np.arange(1, len(x) + 1), shells=faces, shell_part=part.astype(np.int32), solids=np.zeros((0, 8), np.int32), solid_part=np.zeros(0, np.int32),
        parts=[Part(k, name, "trim", True, 0.001, 1000.0, None, 1.0) for k, name in enumerate(walls, 1)],
    )  # fmt: skip
    bags = []
    for middle in ((-1.5, -0.33, 1.0), (-1.7, 0.33, 1.0)):
        for axis in range(3):
            for side in (-0.15, 0.15):
                wide = [0.3, 0.3, 0.3]
                wide[axis] = 0
                bags.append((tuple(np.array(middle) + side * np.eye(3)[axis]), tuple(wide)))
    vents = [((-1.5, -0.33 + side, 1.0), (0.07, 0, 0.07)) for side in (-0.152, 0.152)]
    y, quads, its = _sheets(bags + vents)
    group = np.where(its < 6, 1, np.where(its < 12, 2, 0))
    many = 2 * len(quads)
    riders = Skin(
        rest=y, faces=np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]), uv=np.zeros((len(y), 2), np.float32), group=np.tile(group, 2).astype(np.int16),
        element=np.tile(np.arange(len(quads), dtype=np.int32), 2), groups=["bag_vent", "bag_pink", "bag_white"], on=np.arange(len(y), dtype=np.int32)[:, None],
        shares=np.ones((len(y), 1), np.float32), since=np.full(many, -np.inf, np.float32), until=np.full(many, np.inf, np.float32), stiff=np.full(len(y), -1, np.int16),
    )  # fmt: skip
    ride = _still(y.copy(), len(quads))
    riders.rest[24:48, 0] += 0.25  # folded, the driver's bag lay in the wheel, farther ahead
    ms = [float(k) for k in range(51)]
    row = {
        "ms": ms,
        "kg_s": [KG_S * (k >= 5) for k in range(51)],
        "kelvin": [700.0] * 51,
        "mps": [200.0] * 51,
        "gas_kg": 0.1,
    }
    ride.settings = {"vents": {"driver": row, "passenger": row}}
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]], 1), [-1.8, -6.0, 1.1]
    camera = Camera(
        size=(320, 240),
        K=np.array([[500.0, 0, 160], [0, 500.0, 120], [0, 0, 1]]),
        T_world_cam=T,
        t=np.array([0.0]),
        metric=True,
        scale_anchor="known_size",
        scale_sigma=0.0,
    )
    lamp = Light(
        "area",
        [20.0, 20.0, 20.0],
        pos=[-1.8, -2.5, 4.0],
        quat=geom.up_to(np.array([0, -0.6, 0.8])).tolist(),
        size=[2.0, 1.0],
    )
    return car, _still(x, len(faces)), riders, ride, camera, [lamp]


def test_the_bags_smoke_comes_out_of_the_open_window(scene, monkeypatch):
    monkeypatch.setattr(smoke, "SOON", 0.012)
    monkeypatch.setattr(smoke, "LATER", 0.008)
    car, course, riders, ride, camera, lamps = scene
    ride.t = np.array([-0.01, 0.0, 0.02, END])
    haze, notes = smoke.smoky(car, course, riders, ride, camera, lamps, None, ["doorfrontwindow"], Smoke())
    assert haze.check() == [] and haze.t[0] == pytest.approx(0.005) and haze.t[-1] == pytest.approx(END)
    grams = KG_S * (END - 0.005) * (0.3 + 0.6) / 0.1
    assert notes["smoke_g"] == pytest.approx(grams, rel=0.03) and notes["still_there_g"] == pytest.approx(
        grams, rel=0.05
    )
    cover, light = haze.light[..., 3].astype(float), haze.light[..., :3].astype(float)
    assert cover[0].max() == 0 and cover[-1].max() > 0.05 and light[-1][cover[-1] > 0.05].min() > 0
    window, far_door = (
        _mean(haze, camera, cover[-1], a, b) for a, b in (((-1.9, 1.35), (-1.1, 0.95)), ((-2.65, 0.8), (-2.4, 0.45)))
    )
    assert window > 0.02 and far_door < window / 5


def test_glass_lets_the_light_through_and_not_the_air(scene, monkeypatch):
    monkeypatch.setattr(smoke, "SOON", 0.0)
    monkeypatch.setattr(smoke, "LATER", 1.0)
    car, course, riders, ride, camera, lamps = scene
    ride.t = np.array([-0.01, 0.0, 0.02, 0.012])
    shut = replace(car, parts=[replace(its, look="glass" if "window" in its.name else its.look) for its in car.parts])
    haze, _ = smoke.smoky(shut, course, riders, ride, camera, lamps, None, [], replace(Smoke(), thrown_back=0.0))
    cover, light = haze.light[-1, ..., 3].astype(float), haze.light[-1, ..., 0].astype(float)
    assert cover.max() > 0.05 and (light[cover > 0.05] > 0).mean() > 0.2
    assert _mean(haze, camera, cover, (-1.9, 1.75), (-1.1, 1.5)) == 0


def _mean(haze, camera, cover: np.ndarray, above: tuple[float, float], below: tuple[float, float]) -> float:
    """Over a part of the right side of the car, from its upper left corner to its lower right one in the picture: how far ahead and how high."""
    px, _ = camera.project(np.array([[x, -0.7, z] for x, z in (above, below)]))
    (u0, v0), (u1, v1) = ((px - haze.box[:2]) / 2).astype(int)
    return float(cover[v0:v1, u0:u1].mean())


def test_a_ride_that_says_nothing_of_its_bags_is_refused(scene):
    car, course, riders, ride, camera, lamps = scene
    kept, ride.settings = ride.settings, {}
    with pytest.raises(Refused, match="no_vents"):
        smoke.smoky(car, course, riders, ride, camera, lamps, None, [], Smoke())
    ride.settings = kept
