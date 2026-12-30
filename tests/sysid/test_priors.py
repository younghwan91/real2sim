"""First guesses, against the synthetic domino whose values are known."""

import itertools
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Params, Refused, call, load_engine
from real2sim.synth.truth import Truth
from real2sim.sysid.modules import priors
from real2sim.sysid.priors import DENSITY, OTHER, PAIRS, density, guess, material


def made(truth: Truth, out: Path, **params) -> Params:
    call(priors, {k: truth.dir(k) for k in ("masks", "assets")}, out, params)
    return Params.load(out / "params")


def test_every_contact_and_every_body_gets_a_guess(truth_domino: Truth, tmp_path: Path) -> None:
    values = made(truth_domino, tmp_path).values
    pairs = [f"/pairs/block__{other}:" for other in ("block", "stick", "support")]
    blocks = [o.id for o in truth_domino.load("masks").objects if o.role == "dynamic"]
    contact = {p + what for p in pairs for what in ("friction", "restitution")}
    assert set(values) == contact | {f"/objects/{i}:density" for i in blocks}
    assert all(q.provenance == "estimated" and q.identifiable is None and q.engine is None for q in values.values())


def test_the_true_values_lie_within_two_sigmas(truth_domino: Truth, tmp_path: Path) -> None:
    values, true = made(truth_domino, tmp_path).values, truth_domino.load("params").values
    for name in true:
        q = values[name]
        assert abs(np.log(true[name].value / q.value)) < 2 * q.sigma and q.lo < true[name].value < q.hi, name


def test_only_round_things_get_a_rolling_resistance(truth_slide_bounce: Truth, tmp_path: Path) -> None:
    values = made(truth_slide_bounce, tmp_path).values
    rolling = {name: q for name, q in values.items() if name.endswith(":rolling")}
    assert set(rolling) == {"/pairs/ball__box:rolling", "/pairs/ball__support:rolling"}
    assert all(q.unit == "m" and q.lo < 1e-4 and q.hi > 2e-3 and not q.check() for q in rolling.values())


def test_a_table_may_lean_where_something_can_roll(truth_slide_bounce: Truth, tmp_path: Path) -> None:
    values = made(truth_slide_bounce, tmp_path).values
    leans = {name: q for name, q in values.items() if name.startswith("/tables/")}
    assert set(leans) == {"/tables/support:lean_x", "/tables/support:lean_y"}
    assert all(q.value == 0 and np.degrees(q.sigma) < 0.3 and q.lo < 0 < q.hi and not q.check() for q in leans.values())


def test_the_engine_takes_the_guesses(truth_domino: Truth, tmp_path: Path) -> None:
    params = made(truth_domino, tmp_path)
    assert load_engine("mujoco", truth_domino.load("scene"), params).run([{}])[0] is not None


def test_what_is_hollow_weighs_what_its_wall_weighs(truth_slide_bounce: Truth, tmp_path: Path) -> None:
    ball, box = (truth_slide_bounce.load("assets").get(i) for i in ("ball", "box"))
    objects = [{"id": "ball", "wall_m": 0.002}, {"id": "box", "wall_m": 0.001, "mass_kg": 0.01}]
    solid = made(truth_slide_bounce, tmp_path / "solid").values["/objects/ball:density"]
    values = made(truth_slide_bounce, tmp_path / "hollow", objects=objects).values
    hollow = values["/objects/ball:density"]
    assert hollow.value / solid.value == pytest.approx(1 - (1 - 0.002 / ball.collision[0].size[0]) ** 3)
    assert hollow.lo < solid.value / 20 and hollow.hi > solid.value, "hardly anybody knows how thick a wall is"
    assert values["/objects/box:density"].value == pytest.approx(0.01 / box.volume), "who has weighed it knows better"
    assert density(ball, "tennis ball", {"wall_m": 0.0065}).value == DENSITY["tennis ball"][0], (
        "that is one of a whole ball"
    )
    assert density(box, "paper", {"wall_m": 0.001}).value < 0.15 * DENSITY["paper"][0]


def test_the_recipe_names_what_no_label_says(truth_domino: Truth, tmp_path: Path) -> None:
    before = made(truth_domino, tmp_path / "a").values["/pairs/block__support:friction"]
    after = made(truth_domino, tmp_path / "b", materials={"support": "rubber"}).values["/pairs/block__support:friction"]
    assert after.value > 1.5 * before.value
    with pytest.raises(Refused, match="unknown_material"):
        made(truth_domino, tmp_path / "c", materials={"support": "cheese"})


@pytest.mark.parametrize(
    ("label", "said"),
    [
        ("yellow painted wooden block", "painted wood"),
        ("purple wooden block", "painted wood"),
        ("pointed wooden stick, held by black tape on a turning black disc", "wood"),
        ("glass", "glass"),
        ("old tennis ball", "tennis ball"),
        ("white table tennis ball", "plastic"),
        ("left white pillow with dark piping", "pillow"),
        ("black kettlebell, 30 LB", "metal"),
        ("thing", "unknown"),
    ],
)
def test_the_material_is_read_from_the_label(label: str, said: str) -> None:
    assert material(label) == said


def test_every_pair_of_materials_gives_a_valid_wide_guess() -> None:
    for a, b in itertools.product(DENSITY, repeat=2):
        friction, restitution = guess(a, b)
        assert guess(b, a) == (friction, restitution) and not friction.check() and not restitution.check()
        assert friction.sigma >= 0.3 and restitution.sigma >= 0.15
    assert guess("unknown", "wood")[0].sigma == OTHER[1] >= max(sigma for _, sigma in PAIRS.values())
