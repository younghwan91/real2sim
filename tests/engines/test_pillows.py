"""Soft things and ropes in the MuJoCo adapter, against formulas and against what must never happen."""

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest
from checks import G, Thing, box, build
from scipy.optimize import brentq
from test_filling import bar, grid

from real2sim.contract import Params, Quantity, Refused, Rollout, Rope, Scene, Shape, Soft, load_engine, mesh
from real2sim.engines.mujoco import helpers
from real2sim.engines.mujoco.filling import Filling, Law

UP = [1.0, 0, 0, 0]
FOAM = {"young": 1e4, "poisson": 0.0, "exponent": 0.0}
SMOOTH = {"foam__support": 0.0, "foam__steel": 0.0, "steel__support": 0.0}
ROUGH = {"foam__support": 0.6, "foam__steel": 0.6, "steel__support": 0.6, "foam__foam": 0.6}


def scene(folder: Path, seconds: float, soft: dict, things: dict[str, Thing] | None = None, **changes) -> Scene:
    """`soft`: {id: (nodes, cells)}, all of foam. The rigid things are of steel unless they say otherwise."""
    things = {i: dataclasses.replace(x, surface="steel") for i, x in (things or {}).items()}
    base = build(folder, things, seconds)
    made = dataclasses.replace(
        base,
        roles=base.roles | dict.fromkeys(soft, "dynamic"),
        surfaces=base.surfaces | dict.fromkeys(soft, "foam"),
        soft={i: Soft("solid", material="foam") for i in soft},
        soft0={i: nodes for i, (nodes, _) in soft.items()},
        cells={i: cells for i, (_, cells) in soft.items()},
        **changes,
    )
    assert made.problems() == []
    return made


def params(scene: Scene, foam: dict, friction: dict, density: dict | None = None) -> Params:
    """`friction` may name surfaces that are not in the scene."""
    here = {"support", *scene.surfaces.values()}
    names = {f"/pairs/{k}:friction": v for k, v in friction.items() if set(k.split("__")) <= here}
    names |= {f"/materials/foam:{k}": v for k, v in foam.items()} | {
        f"/objects/{k}:density": v for k, v in (density or {}).items()
    }
    return Params({k: Quantity(float(v), "1", 0, -1, 1e9, "truth", "test") for k, v in names.items()})


def simulate(scene: Scene, *numbers: dict, **settings: float) -> Rollout:
    made = load_engine("mujoco", scene, params(scene, *numbers), **settings).run([{}])[0]
    assert made is not None
    assert made.problems() == []
    return made


def cushion(size=(0.5, 0.34, 0.16), count=(8, 6, 4), at=(0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """A pillow as it lies on a table: a squashed box with a flat underside."""
    nodes, cells = grid((2, 2, 2), count)
    nodes -= [0, 0, 1]
    cube = np.abs(nodes).max(1)
    way = nodes / np.maximum(cube, 1e-9)[:, None]
    reach = np.array(
        [brentq(lambda s, w=w: (np.abs(s * w) ** [3, 3, 2.2]).sum() - 1, 0, 1) if w.any() else 0 for w in way]
    )
    out = way * (reach * cube)[:, None] * np.array(size) / 2 + [*at, size[2] / 2]
    skin = np.unique(mesh.surface(cells))
    low = skin[out[skin, 2] < 0.12 * size[2]]
    out[low, 2] = 0
    return out, cells


def moved(rollout: Rollout, name: str, since: int = 0) -> float:
    """m, how far any node has been from where it was."""
    nodes = rollout.soft[name].astype(float)
    return float(np.linalg.norm(nodes[since:] - nodes[since], axis=-1).max())


def plate(height: float, speed: float) -> Thing:
    """A slab that is driven straight down, its underside at `height` at the start."""
    flat = Shape("box", [0.3, 0.3, 0.02])
    way = lambda t: (np.stack([0 * t, 0 * t, height + 0.01 - speed * t], -1), np.tile(UP, (len(t), 1)))
    return Thing(flat, tuple(way(np.zeros(1))[0][0]), role="driver", motion=way)


# --- the solid ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("fibres", [False, True])
def test_a_squeezed_cube_follows_the_formula(fibres: bool, tmp_path: Path) -> None:
    """Between plates that hold it, which does not matter when it does not get wider; and between smooth ones, where it can,
    but slips away sideways from half its height on. The force is too high by a share that halves with the speed of the
    plate, 0.9 % at 5 cm/s: that is the drag of the implicit step."""
    foam = FOAM | {"poisson": 0.2, "exponent": 3.0} if fibres else FOAM
    nodes, cells = grid((0.1, 0.1, 0.1), (4, 4, 4))
    cube = scene(tmp_path, 2.5, {"cube": (nodes, cells)}, {"plate": plate(0.1005, 0.025)}, soft_hz=240.0)
    made = simulate(cube, foam, SMOOTH if fibres else ROUGH, {"cube": 30.0})
    law, up = Law(*foam.values()), made.driver_force["plate"][:, 2]
    x = made.soft["cube"].astype(float)
    height = (x[:, nodes[:, 2] > 0.099, 2].mean(1) - x[:, nodes[:, 2] < 1e-9, 2].mean(1)) / 0.1
    for long in (0.75, 0.6) if fibres else (0.75, 0.5, 0.4):
        k = np.abs(height - long).argmin()
        force = up[np.abs(made.t - made.soft_t[k]) < 0.01].mean()
        assert force == pytest.approx(-bar(law, height[k])[0] * 0.01, rel=0.01), f"at {long} of its height"
    if not fibres:
        assert made.squeeze.min() > 0.3
        assert made.overlap.max() < 2e-3


@pytest.mark.slow
def test_a_ball_pressed_into_a_block_follows_hertz(tmp_path: Path) -> None:
    """With the correction of Dimitriadis and others (2002) for a layer that sticks to what it lies on. The formula is for
    small loads; on a mesh of 7,000 nodes the force is still 3 to 4 % above it, which is the law's own stiffening."""
    radius, thick, nu = 0.08, 0.12, 0.3
    nodes, cells = grid((2, 2, 1), (14, 14, 8))
    fine = lambda x: x * (0.3 + 0.7 * np.abs(x) ** 1.5)  # small cells under the ball
    nodes = np.stack([0.13 * fine(nodes[:, 0]), 0.13 * fine(nodes[:, 1]), thick * (1 - fine(1 - nodes[:, 2]))], -1)
    way = lambda t: (np.stack([0 * t, 0 * t, thick + radius + 5e-4 - 0.01 * t], -1), np.tile(UP, (len(t), 1)))
    ball = {"ball": Thing(Shape("sphere", [radius]), (0, 0, thick + radius + 5e-4), role="driver", motion=way)}
    foam = FOAM | {"young": 2e4, "poisson": nu}
    made = simulate(scene(tmp_path, 0.55, {"block": (nodes, cells)}, ball), foam, ROUGH | {"foam__steel": 0.0})
    depth = thick + radius - made.pos["ball"][:, 2]
    k = (depth > 0.003) & (depth < 0.005)
    a = -(1.2876 - 1.4678 * nu + 1.3442 * nu**2) / (1 - nu)
    b = (0.6387 - 1.0277 * nu + 1.5164 * nu**2) / (1 - nu)
    c = np.sqrt(radius * depth[k]) / thick / np.pi
    layer = 1 - 2 * a * c + 4 * a**2 * c**2 - 8 * (a**3 + 4 * np.pi**2 / 15 * b) * c**3
    layer += 16 * a * (a**3 + 3 * np.pi**2 / 5 * b) * c**4
    want = 4 / 3 * 2e4 / (1 - nu**2) * np.sqrt(radius) * depth[k] ** 1.5 * layer
    assert made.driver_force["ball"][k, 2].mean() == pytest.approx(want.mean(), rel=0.08)


def test_a_weight_comes_to_rest_where_the_formula_says_and_no_energy_appears(tmp_path: Path) -> None:
    nodes, cells = grid((0.1, 0.1, 0.1), (3, 3, 3))
    slab = {"slab": Thing(Shape("box", [0.12, 0.12, 0.02]), (0, 0, 0.111))}
    block = scene(tmp_path, 1.5, {"block": (nodes, cells)}, slab, soft_hz=240.0)
    made = simulate(block, FOAM | {"loss": 0.5}, ROUGH, {"slab": 4e3, "block": 20.0}, push=1.0)
    weight, law = 4e3 * 0.12**2 * 0.02 * G, Law(1e4, 0.0, 0.0)
    z = made.pos["slab"][::2, 2]  # on the clock of the nodes
    long = brentq(lambda x: -bar(law, x)[0] * 0.01 - weight - 0.01 * 0.1 * 20 * G / 2, 0.2, 1)
    assert z[-1] - 0.01 == pytest.approx(0.1 * long, abs=0.0015)
    assert abs(z[-1] - z[-50]) < 2e-4
    filling = Filling(cells, len(nodes))
    filling.rest(made.unloaded["block"])
    speed = np.gradient(z, made.soft_t)
    stored = np.array([filling.energy(x.astype(float), law) for x in made.soft["block"]])
    total = weight / G * (speed**2 / 2 + G * z) + stored
    assert np.diff(total[3:]).max() < 2e-3 * (total[3] - total[-1]), "no step may add energy"


def test_the_rounding_of_a_box_counts_on_a_soft_thing(tmp_path: Path) -> None:
    nodes, cells = grid((0.1, 0.1, 0.1), (2, 2, 2))
    for radius in (0.0, 0.008):
        slab = {"slab": Thing(box((0.12, 0.12, 0.02), radius), (0, 0, 0.111))}
        block = scene(tmp_path / str(radius), 1.0, {"block": (nodes, cells)}, slab)
        made = simulate(block, FOAM | {"loss": 0.5}, ROUGH, {"slab": 4e3, "block": 20.0}, push=1.0)
        top = made.soft["block"][-1][nodes[:, 2] > 0.099, 2].mean()
        assert made.pos["slab"][-1, 2] - 0.01 == pytest.approx(top, abs=3e-4)


def test_a_pillow_stands_still_in_the_shape_in_which_it_was_seen(tmp_path: Path) -> None:
    pillow = cushion()
    foam = {"young": 1500.0, "poisson": 0.1, "cover": 400.0, "loss": 0.5}
    made = simulate(scene(tmp_path, 3.0, {"pillow": pillow}), foam, ROUGH, {"pillow": 25.0})
    assert np.linalg.norm(made.soft["pillow"][0] - pillow[0], axis=1).max() < 5e-4
    assert moved(made, "pillow") < 5e-4
    sagged = np.linalg.norm(made.unloaded["pillow"] - pillow[0], axis=1).max()
    assert sagged > 2e-3, "its weight does bend it, so the shape without load is another one"
    assert made.contacts == [{"t": 0.0, "a": "pillow", "b": "support"}]


@pytest.mark.parametrize("cloth", [{}, {"cover": 800.0}, {"cover": 800.0, "slack": 0.03, "tension": 0.1}], ids=str)
def test_an_end_that_hangs_over_the_edge_starts_where_it_was_seen(cloth: dict, tmp_path: Path) -> None:
    """It is held by little, so it goes far under a small push: the shape without load has to be found well."""
    pillow, table = cushion(), [[-0.17, -0.4], [0.6, -0.4], [0.6, 0.4], [-0.17, 0.4]]
    foam = {"young": 600.0, "poisson": 0.1, "loss": 0.5} | cloth
    made = simulate(scene(tmp_path, 0.5, {"pillow": pillow}, support=table), foam, ROUGH, {"pillow": 25.0})
    assert np.linalg.norm(made.soft["pillow"][0] - pillow[0], axis=1).max() < 5e-4
    assert moved(made, "pillow") < 5e-4


def test_a_pillow_seen_with_an_uneven_underside_is_laid_flat(tmp_path: Path) -> None:
    """Shapes from a film stand on two or three nodes, with the others up to 2 mm above the table. Nothing soft can stand
    like that, so these nodes go down; the rest must stay where it was seen."""
    nodes, cells = cushion()
    low = np.flatnonzero(nodes[:, 2] == 0)
    nodes[low, 2] = np.random.default_rng(0).uniform(0, 2e-3, len(low)) * (np.arange(len(low)) > 1)
    foam = {"young": 3500.0, "poisson": 0.1, "exponent": 0.0, "loss": 0.15}
    made = simulate(scene(tmp_path, 0.5, {"pillow": (nodes, cells)}), foam, ROUGH, {"pillow": 35.0})
    off = np.linalg.norm(made.soft["pillow"][0] - nodes, axis=1)
    assert off[low].max() < 2.5e-3
    assert np.delete(off, low).max() < 5e-4
    assert moved(made, "pillow") < 5e-4


def test_two_pillows_that_touch_stand_still(tmp_path: Path) -> None:
    pillows = {"left": cushion(at=(0, 0)), "right": cushion(at=(0.5001, 0))}
    foam = {"young": 1500.0, "poisson": 0.1, "loss": 0.5}
    made = simulate(scene(tmp_path, 2.0, pillows), foam, ROUGH, {"left": 25.0, "right": 25.0})
    for name, (nodes, _) in pillows.items():
        assert np.linalg.norm(made.soft[name][0] - nodes, axis=1).max() < 5e-4
        assert moved(made, name) < 5e-4


@pytest.mark.parametrize("turn", [0.0, 0.6])
def test_a_table_carries_a_soft_block_up_to_its_edge(turn: float, tmp_path: Path) -> None:
    """The edge lies at 0.1 m, the block is 0.1 m wide. With its middle 2 cm inside it stays; 2 cm outside it would fall, and a run
    can only start with what lies still."""
    way = np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])  # rows: along the table's two sides
    corners = (np.array([[-0.1, -0.2], [0.1, -0.2], [0.1, 0.2], [-0.1, 0.2]]) @ way).tolist()
    nodes, cells = grid((0.1, 0.1, 0.1), (2, 2, 2))
    inside, outside = (np.concatenate([(nodes[:, :2] + [x, 0]) @ way, nodes[:, 2:]], 1) for x in (0.08, 0.12))
    stays = simulate(
        scene(tmp_path / "in", 0.6, {"block": (inside, cells)}, support=corners), FOAM, ROUGH, {"block": 30.0}
    )
    assert moved(stays, "block") < 2e-3
    falls = scene(tmp_path / "out", 0.6, {"block": (outside, cells)}, support=corners)
    with pytest.warns(UserWarning, match="block does not lie still where it was seen"):
        assert load_engine("mujoco", falls, params(falls, FOAM, ROUGH, {"block": 30.0})).run([{}]) == [None]


def test_a_soft_thing_in_the_air_is_not_put_down_silently(tmp_path: Path) -> None:
    """A millimetre is what the shape of a real thing may be off; from 5 mm on it is another start than the one that was seen."""
    nodes, cells = grid((0.1, 0.1, 0.1), (2, 2, 2))
    low, high = (scene(tmp_path / str(up), 0.1, {"block": (nodes + [0, 0, up], cells)}) for up in (0.001, 0.02))
    assert simulate(low, FOAM, ROUGH, {"block": 30.0}).soft["block"][0, :, 2].min() == pytest.approx(0, abs=1e-4)
    with pytest.warns(UserWarning, match="block does not lie still where it was seen and would start 20 mm away"):
        assert load_engine("mujoco", high, params(high, FOAM, ROUGH, {"block": 30.0})).run([{}]) == [None]


# --- the rope ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("band", [False, True], ids=["strap", "band"])
def test_a_hand_lets_a_ball_down_on_a_pillow(band: bool, tmp_path: Path) -> None:
    ball = {"ball": Thing(Shape("sphere", [0.07]), (0.02, 0, 0.26))}
    kind = {"stretch": 1.34, "length": 0.6} if band else {}
    rope = Rope("strap", "ball", [0, 0, 0.07], [0.02, 0, 0.93], speed=0.15, start=0.2, let_go=0.3, **kind)
    foam = {"young": 3000.0, "poisson": 0.1, "cover": 400.0, "loss": 0.5}
    made = simulate(
        scene(tmp_path, 3.5, {"pillow": cushion()}, ball, ropes=[rope]), foam, ROUGH, {"pillow": 25.0, "ball": 7000.0}
    )
    share, t = made.rope_pull["strap"] / (7000 * mesh.solid(mesh.sphere(0.07))[0] * G), made.t
    top, low = made.rope_top["strap"], made.rope_low["strap"]
    far = np.linalg.norm(top - low, axis=1)
    assert share.min() >= 0
    assert share[t < 0.2] == pytest.approx(1, abs=0.02)
    assert np.diff(top[:, 2]).max() < 1e-9, "the hand never goes up"
    assert np.abs(top[t < 0.2] - top[0]).max() < 1e-9
    falls = (t > 0.3) & (t < 0.5)
    assert np.polyfit(t[falls], top[falls, 2], 1)[0] == pytest.approx(-0.15, rel=1e-3)
    assert share[-1] == pytest.approx(0.3, abs=0.05), "it stops when it feels no more than this"
    if band:
        assert share[-1] == pytest.approx(rope.pull(top[-1], low[-1]), abs=0.01)
        assert far[-1] == pytest.approx(rope.reach(share[-1]), abs=2e-3)
    else:
        assert np.ptp(far) < 5e-3, "a strap keeps its length"
    assert abs(made.pos["ball"][-1, 2] - made.pos["ball"][-200, 2]) < 1e-3
    assert {(c["a"], c["b"]) for c in made.contacts} == {("ball", "pillow"), ("pillow", "support")}
    assert made.overlap.max() < 2e-3


@pytest.mark.parametrize("band", [False, True], ids=["strap", "band"])
def test_a_twisted_band_turns_its_weight_back(band: bool, tmp_path: Path) -> None:
    """The weight swings about the angle at which the band is flat, as a torsion pendulum does."""
    block = {"block": Thing(Shape("box", [0.1] * 3), (0, 0, 0.5))}
    kind = {"stretch": 1.34, "length": 0.6} if band else {}
    rope = Rope("strap", "block", [0, 0, 0.05], [0, 0, 1.15], speed=0.0, start=0.0, width=0.1, turn=0.5, **kind)
    made = simulate(scene(tmp_path, 3.0, {}, block, ropes=[rope]), {}, ROUGH)
    slow = np.sqrt(G * 0.1**2 / (12 * 0.6 * 0.1**2 / 6))  # rad/s, about 2.2 s for a swing
    turned = [rope.turned(UP, now) for now in made.quat["block"]]
    np.testing.assert_allclose(turned, 0.5 * (1 - np.cos(slow * made.t)), atol=0.01)
    np.testing.assert_allclose(made.pos["block"], [[0, 0, 0.5]] * len(made.t), atol=3e-3, err_msg="and it hangs still")


def test_a_loose_rope_does_not_push(tmp_path: Path) -> None:
    """The ball lies on the table, the hand comes down on it: it stays where it is."""
    ball = {"ball": Thing(Shape("sphere", [0.05]), (0, 0, 0.055))}
    rope = Rope("strap", "ball", [0, 0, 0.05], [0, 0, 0.4], speed=0.3, start=0.0, let_go=0.0)
    made = simulate(scene(tmp_path, 0.8, {}, ball, ropes=[rope]), {}, ROUGH)
    assert made.rope_pull["strap"][-1] == 0
    assert made.pos["ball"][-1] == pytest.approx([0, 0, 0.05], abs=1e-3)


# --- promises ----------------------------------------------------------------------------------------


def test_the_same_bytes_alone_and_among_others(tmp_path: Path) -> None:
    ball = {"ball": Thing(Shape("sphere", [0.03]), (0, 0, 0.14))}
    small = scene(tmp_path, 0.2, {"block": grid((0.1, 0.1, 0.1), (2, 2, 2))}, ball)
    numbers = params(small, FOAM | {"cover": 5000.0, "tension": 0.2}, ROUGH, {"ball": 7000.0})
    simulator = load_engine("mujoco", small, numbers, threads=2)
    candidates = [{}, {"/materials/foam:young": 5e3}, {"/materials/foam:slack": 0.01}, {"/objects/block:dx": 0.02}]
    together = simulator.run(candidates * 4)
    assert len(helpers.TEAM) == 2
    ends = [r.soft["block"][-1].tobytes() for r in together[:4]]
    assert len(set(ends)) == len(ends), "every candidate must change the result"
    for candidate, among in zip(candidates * 4, together):
        alone = simulator.run([candidate])[0]
        assert alone.soft["block"].tobytes() == among.soft["block"].tobytes()
        assert alone.pos["ball"].tobytes() == among.pos["ball"].tobytes()


def test_a_rigid_thing_that_slides_over_a_rigid_one_is_refused(tmp_path: Path) -> None:
    fast = {"fast": Thing(box((0.05, 0.05, 0.05), 0.002), (0.3, 0, 0.0255), linvel=(1.0, 0, 0))}
    made = scene(tmp_path, 0.3, {"block": grid((0.1, 0.1, 0.1), (2, 2, 2))}, fast)
    with pytest.warns(UserWarning, match="fast and support slide"):
        assert load_engine("mujoco", made, params(made, FOAM, ROUGH)).run([{}]) == [None]


def test_what_it_cannot_do_it_refuses(tmp_path: Path) -> None:
    nodes, cells = grid((0.1, 0.1, 0.1), (1, 1, 1))
    good = scene(tmp_path, 0.1, {"block": (nodes, cells)}, {"ball": Thing(Shape("sphere", [0.03]), (0, 0, 0.2))})
    full = params(good, FOAM, ROUGH)

    def refusal(scene: Scene, params: Params, candidate: dict | None = None) -> str:
        with pytest.raises(Refused) as refused:
            load_engine("mujoco", scene, params).run([candidate or {}])
        return refused.value.code

    lacking = lambda name: Params({k: v for k, v in full.values.items() if k != name})
    assert refusal(good, lacking("/materials/foam:young")) == "no_material"
    assert refusal(good, lacking("/pairs/foam__steel:friction")) == "no_friction"
    assert refusal(good, lacking("/pairs/foam__support:friction")) == "no_friction"
    assert refusal(good, full, {"/materials/foam:poisson": 0.49}) == "impossible_value"
    assert refusal(good, full, {"/materials/wool:young": 1.0}) == "unknown_parameter"
    assert refusal(good, full, {"/materials/foam:rub": 0.4}) == "not_simulated"
    loose = dataclasses.replace(good, soft={"block": Soft("solid", 3e-4, "foam", cover="loose")})
    assert refusal(loose, full) == "not_simulated"
    sheet = dataclasses.replace(good, soft={"block": Soft("sheet", 1e-3, "foam")}, cells={"block": mesh.surface(cells)})
    assert refusal(sheet, full) == "not_a_solid"
    held = Soft("solid", material="foam", patches={"grip": [7]})
    rope = Rope("strap", "block", None, [0, 0, 1], speed=0.1, start=0.0, patch="grip")
    assert refusal(dataclasses.replace(good, soft={"block": held}, ropes=[rope]), full) == "rope_on_soft"
    square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
    for table in (square[:3], [*square[:2], [0.9, 1.0], [-0.9, 1.0]]):
        assert refusal(dataclasses.replace(good, support=table), full) == "no_rectangle"
    two = scene(tmp_path / "two", 0.1, {"block": (nodes, cells), "other": (nodes + [1, 0, 0], cells)})
    assert refusal(two, params(two, FOAM, {"foam__support": 0.5})) == "no_friction"
    two = dataclasses.replace(two, surfaces={"block": "foam", "other": "wool"})
    assert refusal(two, params(two, FOAM, ROUGH)) == "two_kinds_of_cloth"


def test_a_sound_run_does_not_warn(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulate(scene(tmp_path, 0.05, {"block": grid((0.1, 0.1, 0.1), (2, 2, 2))}), FOAM, ROUGH)
