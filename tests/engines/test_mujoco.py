"""The MuJoCo adapter against closed-form answers and against its own promises."""

import dataclasses
from pathlib import Path

import checks
import numpy as np
import pytest

from real2sim.contract import Params, Quantity, Refused, Rollout, Scene, Shape, call, geom, load_engine, mesh
from real2sim.engines.mujoco import contact, helpers
from real2sim.engines.mujoco.modules import rollout
from real2sim.synth.truth import Truth

BOX = '<geom name="{0}_0" type="box" size="0.01 0.02 0.03" user="0.001"/>'


def scene(folder: Path) -> Scene:
    """Two boxes on the table, one at rest and one sliding towards it."""
    bodies = "".join(
        f'<body name="{i}" pos="{x} 0 0.03"><freejoint name="{i}"/>'
        f'<inertial pos="0 0 0" mass="0.048" diaginertia="2.1e-5 1.6e-5 8e-6"/>{BOX.format(i)}</body>'
        for i, x in (("still", 0.0), ("fast", 0.2))
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scene.xml").write_text(
        f'<mujoco><worldbody><geom name="support" type="plane" size="0 0 1"/>{bodies}</worldbody></mujoco>'
    )
    up = np.array([1.0, 0, 0, 0])
    return Scene(
        folder,
        roles={"still": "dynamic", "fast": "dynamic"},
        surfaces={"still": "wood", "fast": "wood"},
        metric=True,
        duration=0.5,
        pos0={"still": np.array([0, 0, 0.03]), "fast": np.array([0.2, 0, 0.03])},
        quat0={"still": up, "fast": up},
        linvel0={"still": np.zeros(3), "fast": np.array([-1.0, 0, 0])},
        angvel0={"still": np.zeros(3), "fast": np.zeros(3)},
    )


def params(**values: float) -> Params:
    names = {"table": "/pairs/support__wood:friction", "wood": "/pairs/wood__wood:friction"}
    return Params({names[k]: Quantity(v, "1", 0, 0, 5, "truth", "test") for k, v in values.items()})


def test_the_same_bytes_alone_and_among_others(tmp_path: Path) -> None:
    simulator = load_engine("mujoco", scene(tmp_path / "mjcf"), params(table=0.3, wood=0.4), threads=2)
    candidates = [
        {},
        {"/pairs/support__wood:friction": 0.1},
        {"/objects/fast:density": 300.0},
        {"/objects/fast:dy": 0.01, "/objects/fast:dyaw": 0.2},
    ]
    together = simulator.run(candidates * 4)
    assert len(helpers.TEAM) == 2, "that many candidates are shared out to other processes"
    ends = [r.pos["still"][-1] for r in together[:4]]
    assert len({tuple(e) for e in ends}) == len(ends), "every candidate must change the result"
    for candidate, among in zip(candidates * 4, together):
        alone = simulator.run([candidate])[0]
        assert among.problems() == []
        for i in alone.pos:
            np.testing.assert_array_equal(alone.pos[i], among.pos[i])
            np.testing.assert_array_equal(alone.quat[i], among.quat[i])
        np.testing.assert_array_equal(alone.overlap, among.overlap)
        assert alone.contacts == among.contacts


def test_a_helper_that_dies_is_named_and_replaced(tmp_path: Path) -> None:
    simulator = load_engine("mujoco", scene(tmp_path / "mjcf"), params(table=0.3, wood=0.4), threads=2)
    made = simulator.run([{}] * 16)
    helpers.TEAM[0].kill()
    with pytest.raises(RuntimeError, match="helper process .* died"):
        simulator.run([{}] * 16)
    np.testing.assert_array_equal(simulator.run([{}] * 16)[0].pos["fast"], made[0].pos["fast"])


def test_a_candidate_is_the_same_as_other_params(tmp_path: Path) -> None:
    made = scene(tmp_path / "mjcf")
    override = {"/pairs/support__wood:friction": 0.1, "/objects/still:density": 400.0}
    by_candidate = load_engine("mujoco", made, params(table=0.3, wood=0.4)).run([override])[0]
    changed = params(table=0.1, wood=0.4)
    changed.values["/objects/still:density"] = Quantity(400.0, "kg/m^3", 0, 1, 5000, "truth", "test")
    by_params = load_engine("mujoco", made, changed).run([{}])[0]
    for i in by_params.pos:
        np.testing.assert_array_equal(by_candidate.pos[i], by_params.pos[i])


def test_what_the_adapter_refuses(tmp_path: Path) -> None:
    made = scene(tmp_path / "mjcf")
    with pytest.raises(Refused, match="no_friction.*wood__wood"):
        load_engine("mujoco", made, params(table=0.3))
    whole = params(table=0.3, wood=0.4)
    for name in ("/pairs/support__wood:stickiness", "/pairs/steel__wood:friction", "/objects/nobody:density"):
        with pytest.raises(Refused, match="unknown_parameter"):
            load_engine("mujoco", made, whole).run([{name: 1.0}])
    impossible = {
        "/pairs/support__wood:friction": (-0.1, np.nan),
        "/pairs/support__wood:restitution": (-0.2, 1.0),
        "/objects/fast:density": (0.0, -5.0),
        "/objects/fast:dx": (np.inf,),
    }
    for name, values in impossible.items():
        for value in values:
            with pytest.raises(Refused, match=f"impossible_value.*{name}"):
                load_engine("mujoco", made, whole).run([{}, {name: value}])
    other = dataclasses.replace(whole.values["/pairs/support__wood:friction"], engine="bullet4")
    with pytest.raises(Refused, match="other_engine"):
        load_engine("mujoco", made, Params(whole.values | {"/pairs/support__wood:friction": other}))


def test_a_delay_beyond_what_is_known_of_the_driver(truth_domino: Truth) -> None:
    made = truth_domino.load("scene")
    known = {i: np.linspace(made.t0 - 0.1, made.t0 + made.duration + 0.1, len(t)) for i, t in made.driver_t.items()}
    simulator = load_engine("mujoco", dataclasses.replace(made, driver_t=known), truth_domino.load("params"))
    assert None not in simulator.run([{"/drivers/stick:delay": d} for d in (-0.1, 0.1)])
    for delay in (-0.11, 0.11):
        with pytest.raises(Refused, match="driver_unknown.*stick"):
            simulator.run([{"/drivers/stick:delay": delay}])


def test_steps_that_miss_their_goals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    simulator = load_engine("mujoco", scene(tmp_path / "mjcf"), params(table=0.3, wood=0.4))
    assert simulator.run([{}])[0].settings["unsettled_share"] == 0
    monkeypatch.setattr(contact, "PASSES", 0)
    assert simulator.run([{}]) == [None], "a run full of them is worth nothing"


@pytest.mark.parametrize("gap", (0.0, 0.005))
def test_a_blow_on_a_row_of_balls(gap: float) -> None:
    """Balls that touch do not hand it on: the two that were hit leave as one. With a gap the last one flies off alone."""
    e, ball = 0.5, Shape("sphere", [0.02])
    places = -0.05, 0.0, 0.04 + gap
    things = {
        name: checks.Thing(ball, (x, 0, 0.02), linvel=(float(name == "first"), 0, 0), surface="ball")
        for name, x in zip(("first", "middle", "last"), places)
    }
    made = checks.run("mujoco", things, {"ball__ball:friction": 0, "ball__support:friction": 0}, 0.2, bounce=e)
    speed = {i: (x[-1, 0] - x[-2, 0]) * 480 for i, x in made.pos.items()}
    assert sum(speed.values()) == pytest.approx(1, abs=1e-3)
    assert speed["last"] == pytest.approx((1 + e) ** 2 / 4 if gap else (1 + e) / 3, abs=2e-3)
    assert (abs(speed["last"] - speed["middle"]) < 0.01) == (not gap)


def test_every_bounce_comes_in_time() -> None:
    """A ball that leaves the floor with 0.7 of its speed each time comes back when the formula says."""
    e, fall = 0.7, np.sqrt(2 * 0.27 / checks.G)
    ball = checks.Thing(Shape("sphere", [0.03]), (0, 0, 0.3))
    made = checks.run("mujoco", {"ball": ball}, {"block__support:friction": 0.3, "block__support:restitution": e}, 1.0)
    way = np.diff(made.pos["ball"][:, 2])
    lowest = 1 + np.flatnonzero((way[:-1] < 0) & (way[1:] > 0))
    exact = fall * (1 + 2 * np.cumsum([0, e, e**2, e**3]))
    assert made.t[lowest] == pytest.approx(exact, abs=4e-3)  # two samples


@pytest.mark.parametrize("dt", (1 / 960, 1 / 480))
def test_what_rolls_comes_to_rest(dt: float) -> None:
    """After v^2 (1 + k) r / (2 g b): b is the lever of rolling resistance, k is 2/5 for a ball and 1/2 for a can. A ball without
    resistance keeps its speed, and nothing starts to move by itself."""
    r, lever, speed = 0.03, 6e-4, 0.35
    ball, can = Shape("sphere", [r]), Shape("cylinder", [r, 0.08])
    lying = tuple(geom.rotvec_to_quat([np.pi / 2, 0, 0]))
    rolls = {"linvel": (speed, 0, 0), "angvel": (0, speed / r, 0)}
    things = {
        "ball": checks.Thing(ball, (0, 0, r), surface="felt", **rolls),
        "can": checks.Thing(can, (0, 0.3, r), lying, surface="felt", **rolls),
        "free": checks.Thing(ball, (0, 0.6, r), surface="glass", **rolls),
        "still": checks.Thing(ball, (0, 0.9, r), surface="felt"),
    }
    values = {"felt__support:friction": 0.4, "glass__support:friction": 0.4, "felt__support:rolling": lever}
    values |= {"felt__felt:friction": 0.4, "felt__glass:friction": 0.4}
    made = checks.run("mujoco", things, values, 3.0, dt=dt)
    way = {i: made.pos[i][-1, 0] for i in things}
    for name, k in (("ball", 0.4), ("can", 0.5)):
        assert way[name] == pytest.approx(speed**2 * (1 + k) * r / (2 * checks.G * lever), rel=0.01)
        assert np.ptp(made.pos[name][made.t > 2.9], 0).max() < 1e-5
    assert way["free"] == pytest.approx(3 * speed, rel=1e-3)
    assert np.ptp(made.pos["still"][:, :2], 0).max() < 1e-9


def test_a_ball_rolls_down_a_table_that_leans() -> None:
    """With g times the lean over 1 + k, k being 2/5, in the direction in which it goes down. Friction holds a block."""
    r, (east, north) = 0.03, (0.006, -0.004)
    things = {
        "ball": checks.Thing(Shape("sphere", [r]), (0, 0, r), surface="felt"),
        "block": checks.Thing(checks.box((0.04, 0.04, 0.04)), (0, 0.5, 0.02), surface="felt"),
    }
    values = {"felt__support:friction": 0.4, "felt__felt:friction": 0.4}
    made = checks.run("mujoco", things, values, 1.5, lean=(east, north))
    assert made.pos["ball"][-1, :2] == pytest.approx(np.array([east, north]) * checks.G * 1.5**2 / 2 / 1.4, rel=0.01)
    assert np.ptp(made.pos["block"][:, :2], 0).max() < 1e-4


def test_a_ball_stops_on_what_carries_it() -> None:
    """On a board that slides freely the ball comes to rest against the board, and both share its momentum."""
    r, speed, ball = 0.03, 0.3, Shape("sphere", [0.03])
    things = {
        "board": checks.Thing(checks.box((0.8, 0.2, 0.02)), (0, 0, 0.01), surface="board"),
        "ball": checks.Thing(ball, (-0.3, 0, 0.02 + r), linvel=(speed, 0, 0), angvel=(0, speed / r, 0), surface="felt"),
    }
    values = {"board__support:friction": 0, "board__felt:friction": 0.5, "felt__support:friction": 0.5}
    made = checks.run("mujoco", things, values | {"board__felt:rolling": 3e-3}, 0.8)
    mass = {i: mesh.solid(checks.solid(x.shape))[0] for i, x in things.items()}
    both = speed * mass["ball"] / sum(mass.values())
    ends = [(made.pos[i][-1, 0] - made.pos[i][-49, 0]) * 10 for i in things]
    assert ends == pytest.approx([both, both], rel=0.02)


def test_what_flies_turns_on() -> None:
    """The torque ends with the contact: after a hop nothing holds the turning back."""
    r, spin = 0.03, (0, 20.0, 0)
    ball = checks.Thing(Shape("sphere", [r]), (0, 0, r), linvel=(0.6, 0, 1.0), angvel=spin, surface="felt")
    slab = checks.Thing(checks.box((0.1, 0.1, 0.02)), (0, 0.5, 0.01))
    values = {"felt__support:friction": 0.4, "felt__support:rolling": 1e-3, "block__support:friction": 0.4}
    made = checks.run("mujoco", {"ball": ball, "slab": slab}, values | {"block__felt:friction": 0.4}, 0.18)
    turned = geom.quat_to_rotvec(geom.quat_mul(made.quat["ball"][-1], geom.quat_conj(made.quat["ball"][-49])))
    assert turned == pytest.approx(np.multiply(spin, 0.1), abs=2e-3)


def test_contacts_name_the_first_touch(tmp_path: Path) -> None:
    rollout = load_engine("mujoco", scene(tmp_path / "mjcf"), params(table=0.0, wood=0.4)).run([{}])[0]
    first = {(c["a"], c["b"]): c["t"] for c in rollout.contacts}
    assert first["fast", "support"] < 0.01 and first["still", "support"] < 0.01
    assert first["fast", "still"] == pytest.approx(0.18, abs=0.003)  # 20 cm apart, 2 cm thick, 1 m/s


@pytest.mark.parametrize("bounce", (0.0, 0.3), ids=("plain", "bouncing"))
@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_closed_form(check, bounce: float) -> None:
    checks.demand(check, "mujoco", (bounce,))


def lean(quat: np.ndarray) -> np.ndarray:
    """Degrees between a block's long axis and the vertical."""
    return np.degrees(np.arccos(np.clip(np.abs(geom.quat_to_mat(quat)[..., 2, 2]), 0, 1)))


@pytest.mark.parametrize("take", ["truth_domino", "truth_domino_take2"])
def test_synthetic_domino(take: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """The truth has a quarter of the time step, half the contact time, and hulls for the rounded boxes."""
    truth: Truth = request.getfixturevalue(take)
    call(rollout, {k: truth.dir(k) for k in ("scene", "params")}, tmp_path)
    mine, true, fps = Rollout.load(tmp_path / "rollout"), truth.load("rollout"), truth.load("clip").fps
    blocks = list(truth.load("scene").pos0)
    hit = min(c["t"] for c in true.contacts if "support" not in (c["a"], c["b"]))
    before = np.linspace(0, hit, 50)
    late = {}
    for i in blocks:
        (p, q), (true_p, true_q) = mine.at(i, before), true.at(i, before)
        assert np.linalg.norm(p - true_p, axis=-1).max() < 1e-3 and np.degrees(geom.quat_angle(q, true_q)).max() < 1
        late[i] = fps * (mine.t[np.argmax(lean(mine.quat[i]) > 3)] - true.t[np.argmax(lean(true.quat[i]) > 3)])
    assert max(map(abs, late.values())) <= 0.5, late
    order = [sorted(blocks, key=lambda i: np.argmax(lean(r.quat[i]) > 3)) for r in (mine, true)]
    assert order[0] == order[1]
    assert longest_overlap(mine) <= 0.010


def test_a_domino_that_bounces_does_not_sink_in(truth_domino: Truth) -> None:
    """A fit gives every pair a restitution."""
    simulator = load_engine("mujoco", truth_domino.load("scene"), truth_domino.load("params"))
    pairs = [f"/pairs/block__{other}:restitution" for other in ("block", "stick", "support")]
    for made in simulator.run([dict.fromkeys(pairs, e) for e in (0.1, 0.3, 0.6)]):
        assert made is not None and longest_overlap(made) <= 0.010 and made.overlap[-1] < 1e-4


def longest_overlap(made: Rollout, limit: float = 1e-3) -> float:
    """Seconds for which things are deeper than `limit` in each other without a break."""
    deep = "".join("x" if o > limit else " " for o in made.overlap).split()
    return max(map(len, deep), default=0) * (made.t[1] - made.t[0])
