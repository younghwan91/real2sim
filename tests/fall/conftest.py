"""A ball above a table, and a ball and a block above two pillows, as scenes without an engine; and what a run would be, made by hand."""

import dataclasses

import numpy as np
import pytest

from real2sim.contract import Camera, Rollout, Scene, Soft, geom, mesh

RATE, T0, FPS = 480.0, 2.9, 30.0
XML = """<mujoco><worldbody><geom name="support" type="plane" size="0 0 1"/>
<body name="ball" pos="0 0 0.4"><freejoint name="ball"/><geom type="sphere" size="0.0335"/></body>{more}</worldbody></mujoco>"""
BLOCK = '<body name="block" pos="0.25 0.7 0.35"><freejoint name="block"/><geom type="box" size="0.0073 0.01225 0.0375"/></body>'
TOP = 0.15  # m, of both pillows


def _scene(folder, more, **said):
    (folder / "mjcf").mkdir(exist_ok=True)
    (folder / "mjcf" / "scene.xml").write_text(XML.format(more=more))
    return Scene(folder / "mjcf", metric=True, t0=T0, record_hz=RATE, **said)


@pytest.fixture
def scene(tmp_path):
    still, turn = np.zeros(3), np.array([1.0, 0, 0, 0])
    made = _scene(
        tmp_path, "", roles={"ball": "dynamic"}, surfaces={"ball": "felt"}, duration=2.0, pos0={"ball": np.array([0, 0, 0.4])},
        quat0={"ball": turn}, linvel0={"ball": still}, angvel0={"ball": still},
    )  # fmt: skip
    made.save(tmp_path / "scene")
    return Scene.load(tmp_path / "scene")


@pytest.fixture
def two_pillows(tmp_path):
    """Two boxes of cloth and filling side by side; the ball hangs over the left one and the block over the right one."""
    still, up = np.zeros(3), np.array([1.0, 0, 0, 0])
    box = mesh.box(np.array([0.5, 0.6, TOP]), 0.0)
    corners, index = np.unique(box.vertices.round(6), axis=0, return_inverse=True)
    faces = index.reshape(-1)[box.faces]
    # eight corners in the order of their coordinates; five cells fill the box
    cells = np.array([[0, 4, 2, 1], [6, 4, 7, 2], [5, 4, 1, 7], [3, 1, 2, 7], [4, 2, 1, 7]])
    size = mesh.sizes(corners, cells)
    cells[size < 0] = cells[size < 0][:, [1, 0, 2, 3]]
    middles = {"left": np.array([-0.26, 0.7, TOP / 2]), "right": np.array([0.26, 0.7, TOP / 2])}
    soft = Soft("solid", 3e-4, "pillow", cover="loose")
    made = _scene(
        tmp_path, BLOCK, roles={"ball": "dynamic", "block": "dynamic", "left": "dynamic", "right": "dynamic"},
        surfaces={"ball": "felt", "block": "paint", "left": "cotton", "right": "cotton"}, duration=5.0, soft_hz=FPS,
        pos0={"ball": np.array([-0.25, 0.7, 0.4]), "block": np.array([0.25, 0.7, 0.4])}, quat0={"ball": up, "block": up},
        linvel0={"ball": still, "block": still}, angvel0={"ball": still, "block": still}, soft=dict.fromkeys(middles, soft),
        soft0={i: corners * 0.98 + m for i, m in middles.items()}, cells=dict.fromkeys(middles, cells),
        cover0={i: corners + m for i, m in middles.items()}, cover_faces=dict.fromkeys(middles, faces),
    )  # fmt: skip
    made.save(tmp_path / "two")
    return Scene.load(tmp_path / "two")


@pytest.fixture
def camera():
    """It looks along y and 11 degrees down, over 240 frames."""
    down = np.radians(11.0)
    turn = np.array([[1, 0, 0], [0, -np.sin(down), np.cos(down)], [0, -np.cos(down), -np.sin(down)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = turn, [0, 0, 0.38]
    K = np.array([[1070, 0, 640], [0, 1070, 360], [0, 0, 1.0]])
    return Camera((1280, 720), K, T, np.arange(240) / FPS, metric=True, scale_sigma=0.01, scale_anchor="known_size")


def hopping(height, hops, dent=0.04, flat=0.0, rest=400):
    """Heights over the cloth of a thing that falls on it from `height`, dents it and hops as high as told, each time from the cloth."""
    ways = [height - geom.GRAVITY * np.arange(0, np.sqrt(2 * height / geom.GRAVITY), 1 / RATE) ** 2 / 2]
    first = len(ways[0])
    for hop in hops:
        ways.append(-dent * np.sin(np.pi * np.arange(0, 0.06, 1 / RATE) / 0.06))
        speed = np.sqrt(2 * geom.GRAVITY * hop)
        s = np.arange(0, 2 * speed / geom.GRAVITY, 1 / RATE)
        ways.append(speed * s - geom.GRAVITY * s**2 / 2)
    return np.concatenate([*ways, np.full(rest, -0.012 - flat)]), first


@pytest.fixture
def by_hand():
    """A run of `two_pillows`: the ball hops twice, the block dents its pillow and falls over; the right pillow slides by 2 cm."""

    def run(scene, start=T0):
        ways = {
            "ball": hopping(0.4 - 0.0335 - TOP, [0.08, 0.03]),
            "block": hopping(0.4 - 0.0375 - TOP, [0.02], 0.02, 0.018),
        }
        count = max(len(z) for z, _ in ways.values())
        t, pos, quat, touch = start + np.arange(count) / RATE, {}, {}, {}
        for (i, (z, first)), half in zip(ways.items(), (0.0335, 0.0375)):
            pos[i] = np.tile(scene.pos0[i], (count, 1))
            pos[i][:, 2] = TOP + half + np.append(z, np.full(count - len(z), z[-1]))
            touch[i], quat[i] = start + first / RATE, np.tile([1.0, 0, 0, 0], (count, 1))
        over = np.clip((t - touch["block"]) / 0.2, 0, 1) * np.pi / 2
        quat["block"] = geom.rotvec_to_quat(np.outer(over, [0, 1.0, 0]))
        slow = start + np.arange(int((t[-1] - start) * FPS + 1e-6) + 1) / FPS
        goes = np.clip((slow - touch["block"]) / 0.3, 0, 1)[:, None, None]
        moved = {
            "left": np.zeros((len(slow), len(scene.cover0["left"]), 3)),
            "right": goes * np.array([0.02, 0, 0]) * np.ones((1, 8, 1)),
        }
        lower = np.isclose(scene.cover0["left"][:, 2], TOP, atol=1e-3)
        moved["left"][:, lower, 2] = -0.01 * np.exp(-(((slow - touch["ball"]) / 0.1) ** 2))[:, None]
        soft = {i: np.repeat(x[None], len(slow), 0).astype(np.float32) for i, x in scene.soft0.items()}
        roll = Rollout(
            t, pos, quat, np.zeros(count), [{"t": touch["ball"], "a": "ball", "b": "left"}, {"t": touch["block"], "a": "block", "b": "right"}],
            "hand@1", soft_t=slow, soft=soft, cover={i: (x + moved[i]).astype(np.float32) for i, x in scene.cover0.items()},
            unloaded=dict(scene.soft0), squeeze=np.ones(count),
        )  # fmt: skip
        return (
            roll,
            moved,
            {
                "carried_by": {"ball": ["left"], "block": ["right"]},
                "left": dict.fromkeys(touch, False),
                "last_touch_s": {i: float(t[-1]) for i in touch},
                "ended_s": float(t[-1]),
            },
        )

    return run


@pytest.fixture
def later():
    """A scene that begins at another time, for runs that go on from the end of a clip."""
    return lambda scene, t: dataclasses.replace(scene, t0=t, duration=scene.duration - (t - scene.t0))
