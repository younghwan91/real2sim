"""What a run costs and how long it takes, said before it starts."""

from __future__ import annotations

import tomllib

import pytest

from real2sim.core import PROJECT, discover
from real2sim.core.recipe import load
from real2sim.dashboard.drafts import price

RECIPES = PROJECT / "recipes"
DOMINO = price.Clip(240, (1280, 720))


@pytest.fixture(scope="module", autouse=True)
def modules() -> None:
    discover.discover()


def test_the_real_domino_costs_what_its_steps_have_cost() -> None:
    said = price.of(load(RECIPES / "domino.toml"), DOMINO)
    # billed on 28 December 2026: masks 0.0356, register 0.0039, track 0.0270, fit 0.0157, dress 0.0219, drawing 0.2755
    for step, usd in {"masks": 0.0356, "register": 0.0039, "track": 0.027, "fit": 0.0157, "dress": 0.0219}.items():
        assert said.steps[step].usd == pytest.approx(usd, rel=0.1), step
    assert said.steps["frames"].usd == pytest.approx(0.2755, rel=0.1)
    assert said.usd == pytest.approx(sum(step.usd for step in said.steps.values()))
    assert said.usd < said.at_most_usd < 3 * said.usd
    assert 15 * 60 < said.seconds < sum(step.seconds for step in said.steps.values())  # some steps run side by side


def test_a_run_on_this_computer_costs_nothing() -> None:
    said = price.of(load(RECIPES / "offline.toml"), price.Clip(60, (384, 216)))
    assert said.usd == said.at_most_usd == 0 and not said.limits
    assert 15 < said.seconds < 40  # 17 to 25 on several computers


def test_no_container_can_run_longer_than_the_price_allows() -> None:
    recipe = load(RECIPES / "domino.toml")
    said = price.of(recipe, DOMINO)
    assert set(said.limits) == {name for name, step in recipe.steps.items() if step.runtime.where == "modal"}
    for name, limit in said.limits.items():
        assert said.steps[name].seconds < limit <= recipe.steps[name].runtime.timeout_s, name


def test_a_longer_film_costs_more_and_a_smaller_one_less() -> None:
    recipe = load(RECIPES / "domino.toml")
    long, small = (price.of(recipe, price.Clip(*clip)).usd for clip in ((480, (1280, 720)), (240, (640, 480))))
    assert long > 1.5 * price.of(recipe, DOMINO).usd > 1.5 * small


def test_what_is_done_already_costs_nothing_again() -> None:
    recipe = load(RECIPES / "domino.toml")
    whole, left = price.of(recipe, DOMINO), price.of(recipe, DOMINO, kept={"film", "masks", "register", "track"})
    assert left.usd == pytest.approx(whole.usd - sum(whole.steps[name].usd for name in ("masks", "register", "track")))
    assert left.at_most_usd < whole.at_most_usd and left.seconds < whole.seconds - 200


@pytest.mark.parametrize("chain", sorted((RECIPES / "chains").glob("*.toml")), ids=lambda path: path.stem)
def test_every_step_of_a_chain_was_measured(chain) -> None:
    used = {step["use"] for step in tomllib.loads(chain.read_text())["steps"].values()}
    assert used <= set(price.MEASURED)


def test_what_waits_for_nothing_runs_side_by_side() -> None:
    needs = {"a": set(), "b": {"a"}, "c": {"a"}, "d": {"b", "c"}}
    assert price.ends(needs, {"a": 1, "b": 10, "c": 3, "d": 2}) == {"a": 1, "b": 11, "c": 4, "d": 13}
