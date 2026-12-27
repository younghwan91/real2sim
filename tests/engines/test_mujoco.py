"""The MuJoCo adapter against closed-form answers and against its own promises."""

import dataclasses
from pathlib import Path

import checks
import numpy as np
import pytest

from real2sim.contract import Params, Quantity, Refused, Rollout, Scene, call, geom, load_engine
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
    together = simulator.run(candidates)
    ends = [r.pos["still"][-1] for r in together]
    assert len({tuple(e) for e in ends}) == len(ends), "every candidate must change the result"
    for candidate, among in zip(candidates, together):
        alone = simulator.run([candidate])[0]
        assert among.problems() == []
        for i in alone.pos:
            np.testing.assert_array_equal(alone.pos[i], among.pos[i])
            np.testing.assert_array_equal(alone.quat[i], among.quat[i])
        np.testing.assert_array_equal(alone.overlap, among.overlap)
        assert alone.contacts == among.contacts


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


def test_the_rollout_says_whether_it_could_bounce(tmp_path: Path) -> None:
    simulator = load_engine("mujoco", scene(tmp_path / "mjcf"), params(table=0.3, wood=0.4))
    still, bouncing = simulator.run([{}, {"/pairs/support__wood:restitution": 0.3}])
    assert [r.settings["restitution_model"] for r in (still, bouncing)] == ["none", "second"]


def test_contacts_name_the_first_touch(tmp_path: Path) -> None:
    rollout = load_engine("mujoco", scene(tmp_path / "mjcf"), params(table=0.0, wood=0.4)).run([{}])[0]
    first = {(c["a"], c["b"]): c["t"] for c in rollout.contacts}
    assert first["fast", "support"] < 0.01 and first["still", "support"] < 0.01
    assert first["fast", "still"] == pytest.approx(0.18, abs=0.003)  # 20 cm apart, 2 cm thick, 1 m/s


@pytest.mark.parametrize("bounce", (0.0, 0.3), ids=("plain", "bouncing"))
@pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
def test_closed_form(check, bounce: float, request: pytest.FixtureRequest) -> None:
    if check is checks.turn_and_slide and bounce:
        why = "the second contact model lets things that slide hop: 4.9 % and 1.8 mm off"
        request.applymarker(pytest.mark.xfail(reason=why, raises=AssertionError, strict=True))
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
    """A fit gives every pair a restitution, and then the contacts are of another kind."""
    simulator = load_engine("mujoco", truth_domino.load("scene"), truth_domino.load("params"))
    pairs = [f"/pairs/block__{other}:restitution" for other in ("block", "stick", "support")]
    for made in simulator.run([dict.fromkeys(pairs, e) for e in (0.1, 0.3, 0.6)]):
        assert made is not None and longest_overlap(made) <= 0.010 and made.overlap[-1] < 1e-4


def longest_overlap(made: Rollout, limit: float = 1e-3) -> float:
    """Seconds for which things are deeper than `limit` in each other without a break."""
    deep = "".join("x" if o > limit else " " for o in made.overlap).split()
    return max(map(len, deep), default=0) * (made.t[1] - made.t[0])
