"""The loop of `fall.steps` around an adapter that is not SuperDex: things fall on two springs. And whether the real adapter has what the loop
takes from it: that can be read in its source, while the engine itself is only in its container."""

import ast
import dataclasses
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import real2sim
from real2sim.contract import Params, Quantity
from real2sim.fall import steps, told

ADAPTER = Path(real2sim.__file__).parent / "engines" / "superdex"
HALF, TOP = {"ball": 0.0335, "block": 0.0375}, 0.15  # m, and the height of the pillows in `two_pillows`


@dataclasses.dataclass(frozen=True)
class Settings:
    dt: float = 0.0
    iterations: int = 8


class Thing:
    def __init__(self, name, scene):
        self.name, self.held = name, None
        self.state = np.r_[scene.pos0[name], scene.quat0[name]].astype(float)
        self.speed = scene.linvel0[name].astype(float).copy()


class World:
    """Each cover is a spring over its area with a damper; its nodes go down with what presses on them."""

    def __init__(self, scene, values, settings, found, low):
        self.scene, self.values = scene, values
        self.moving = {i: Thing(i, scene) for i in scene.pos0}
        self.fillings = {i: types.SimpleNamespace(x=np.asarray(found[i][1], float)) for i in scene.soft}
        self.covers = {i: types.SimpleNamespace(x=np.asarray(found[i][2], float)) for i in scene.soft}
        self.first = {i: a.x.copy() for i, a in self.covers.items()}
        self.named = {i: [Skin(self, i)] for i in scene.soft}
        self.world = types.SimpleNamespace(get_solver_stats=lambda: types.SimpleNamespace(max_non_linear_iters=3))
        self.closed = False

    def step(self, dt):
        for i, a in self.covers.items():
            a.x = self.first[i].copy()
        for i, thing in self.moving.items():
            force, thing.held = np.array([0, 0, -9.81 * 0.06]), None
            for j, a in self.covers.items():
                x, y = self.first[j][:, 0], self.first[j][:, 1]
                over = x.min() < thing.state[0] < x.max() and y.min() < thing.state[1] < y.max()
                deep = self.first[j][:, 2].max() - (thing.state[2] - HALF[i])
                if over and deep > 0:
                    force[2] += max(200 * deep - 1.2 * thing.speed[2], 0)
                    thing.held = j
                    a.x[:, 2] -= deep / 4
            floor = HALF[i] - thing.state[2]
            force[2] += max(200 * floor - 3 * thing.speed[2], 0) if floor > 0 else 0
            thing.speed += force / 0.06 * dt
            thing.state[:3] += thing.speed * dt
        return True

    def close(self):
        self.closed = True


class Skin:
    def __init__(self, world, name):
        self.world, self.name = world, name

    def get_contact_force_from_actor_world(self, thing):
        return [0, 0, 1.0 if thing.held == self.name else 0.0]

    def get_contact_points_world(self):
        return [types.SimpleNamespace(distance=-3e-4)]


@pytest.fixture
def adapter(monkeypatch):
    """A module in the place of `engines.superdex`."""
    package, world = types.ModuleType("real2sim.engines.superdex"), types.ModuleType("real2sim.engines.superdex.world")
    package.NAME, package.VERSION, package.__path__ = "springs", "1", []
    package.load = lambda scene, params, **own: types.SimpleNamespace(settings=Settings(**own))
    world.TOUCH, world.World, world.Lost, world.REST, world.PATIENCE = 0.02, World, RuntimeError, 25, 300
    world._place = lambda a: (a.state[:3].copy(), a.state[3:].copy())
    world._nodes = world._nodes_at_start = lambda a: a.x.copy()

    def between(times, x, when):
        k = np.clip(np.searchsorted(times, when + 1e-9, "right") - 1, 0, len(times) - 2)
        u = np.clip((when - times[k]) / (times[k + 1] - times[k]), 0, 1).reshape(-1, *[1] * (x.ndim - 1))
        return x[k] * (1 - u) + x[k + 1] * u

    world._between = between
    package.world = world
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, world.__name__, world)
    return world


def found(scene, higher=0.0):
    """What the adapter's search gives: here the cover lies `higher` m than it is seen."""
    up = np.array([0, 0, higher])
    return {i: (scene.soft0[i], scene.soft0[i] + up, scene.cover0[i] + up) for i in scene.soft}, 0.0


SCHEDULE = [[3.2, 1 / 480], [3.2, 1 / 240], [4.2, 1 / 240], [7.9, 1 / 60]]


def test_a_run_is_told_from_the_shapes_that_are_seen(two_pillows, adapter, camera):
    params = Params({"/materials/pillow:loss": Quantity(0.47, "", 0.0, 0.0, 1.0, "estimated", "test")})
    values, settings, asked = steps.numbers(two_pillows, params, {}, 1 / 480)
    assert (values["/materials/pillow:loss"], asked["/materials/pillow:loss"], settings.dt) == (0, 0.47, 1 / 480)
    told_ = []
    for higher in (0.0, 0.007):  # the engine's rest beside the picture is no height of fall
        roll, moved, went = steps.run(two_pillows, values, settings, found(two_pillows, higher), SCHEDULE)
        assert roll.check() == []
        told_.append(told.tell(two_pillows, roll, moved, went, camera, 0.0305, [95])["numbers"])
        assert went["started_higher_mm"]["ball"] == pytest.approx(1e3 * higher)
        assert went["ended_s"] < 6  # it does not wait for the end when everything rests
        assert went["seconds_per_step"].keys() == {"1/480 s", "1/240 s", "1/60 s"}
        np.testing.assert_allclose(moved["left"][0], 0)
    one, two = told_
    # a touch is seen at the end of a step, in which it falls by 4 mm, and such steps are 2 mm ahead of the parabola by then
    assert one["ball:fell_m"] == pytest.approx(0.4 - HALF["ball"] - TOP, abs=0.008)
    assert (one["ball:on_left"], one["block:on_right"], one["ball:rests"], one["block:rests"]) == (1, 1, 1, 1)
    assert one["ball:rebounds"] == 1
    for k in ("ball:touch_frame", "ball:deepest_m", "ball:rebound_m", "ball:rest_px_y", "block:rest_frame"):
        assert two[k] == pytest.approx(one[k], abs=1e-6), k


def test_what_rolls_off_has_left_and_the_run_ends(two_pillows, adapter):
    away = dataclasses.replace(two_pillows, linvel0=two_pillows.linvel0 | {"ball": np.array([0, 0.9, 0])})
    values, settings, _ = steps.numbers(away, Params({}), {}, 1 / 480)
    _, _, went = steps.run(away, values, settings, found(away), SCHEDULE)
    assert went["left"] == {"ball": True, "block": False}
    assert went["carried_by"] == {"ball": [], "block": ["right"]}
    assert went["ended_s"] < 6
    assert went["last_touch_s"]["ball"] < went["ended_s"] - 0.1
    roll, _, _ = steps.run(away, values, settings, found(away), [[3.3, 1 / 240]], whole=True)
    assert roll.t[-1] == pytest.approx(3.3, abs=0.003)


@pytest.mark.skipif(not ADAPTER.exists(), reason="the adapter is not here")
def test_the_real_adapter_has_what_the_loop_takes():
    tree = ast.parse((ADAPTER / "world.py").read_text())
    names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for node in tree.body:
        for target in getattr(node, "targets", []):
            names |= {t.id for t in ast.walk(target) if isinstance(t, ast.Name)}
    own = inspect.getsource(steps)
    asked = [
        a.name
        for n in ast.walk(ast.parse(own))
        if isinstance(n, ast.ImportFrom) and n.module == "engines.superdex.world"
        for a in n.names
    ]
    assert {"World", "TOUCH", "_place"} <= set(asked) <= names
    assert {"REST", "PATIENCE"} <= names
    world = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "World")
    methods = {n.name: [a.arg for a in n.args.args] for n in world.body if isinstance(n, ast.FunctionDef)}
    assert methods["__init__"] == ["self", "scene", "values", "settings", "found", "low"]
    assert methods["start"] == ["scene", "values", "settings"]
    assert methods["step"] == ["self", "dt"]
    held = {
        n.attr
        for n in ast.walk(world)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
    }
    assert {"moving", "fillings", "covers", "named", "world"} <= held
    init = ast.parse((ADAPTER / "__init__.py").read_text())
    assert {"load"} <= {n.name for n in init.body if isinstance(n, ast.FunctionDef)}
