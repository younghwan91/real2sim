"""What a run costs and how long it takes, said before it starts."""

from __future__ import annotations

import tomllib

import pytest

from real2sim.core import PROJECT, discover
from real2sim.core.recipe import load
from real2sim.dashboard.drafts import price

RECIPES = PROJECT / "recipes"


@pytest.fixture(scope="module", autouse=True)
def modules() -> None:
    discover.discover()


def test_the_real_domino_costs_what_its_steps_have_cost() -> None:
    said = price.of(load(RECIPES / "domino.toml"), 240)
    # billed on 28 December 2026: masks 0.0356, register 0.0039, track 0.0270, fit 0.0157, dress 0.0219, drawing 0.2755
    for step, usd in {"masks": 0.0356, "register": 0.0039, "track": 0.027, "fit": 0.0157, "dress": 0.0219}.items():
        assert said.steps[step].usd == pytest.approx(usd, rel=0.1), step
    assert said.steps["frames"].usd == pytest.approx(0.2755, rel=0.1)
    assert said.usd == pytest.approx(sum(step.usd for step in said.steps.values()))
    assert said.usd < said.at_most_usd < 3 * said.usd
    assert 15 * 60 < said.seconds < sum(step.seconds for step in said.steps.values())  # some steps run side by side


def test_a_run_on_this_computer_costs_nothing() -> None:
    said = price.of(load(RECIPES / "offline.toml"), 60)
    assert said.usd == said.at_most_usd == 0 and 5 < said.seconds < 60 and not said.limits


def test_no_container_can_run_longer_than_the_price_allows() -> None:
    recipe = load(RECIPES / "domino.toml")
    said = price.of(recipe, 240)
    assert set(said.limits) == {name for name, step in recipe.steps.items() if step.runtime.where == "modal"}
    for name, limit in said.limits.items():
        assert said.steps[name].seconds < limit <= recipe.steps[name].runtime.timeout_s, name


def test_a_longer_film_costs_more() -> None:
    recipe = load(RECIPES / "domino.toml")
    assert price.of(recipe, 480).usd > 1.5 * price.of(recipe, 240).usd


@pytest.mark.parametrize("chain", sorted((RECIPES / "chains").glob("*.toml")), ids=lambda path: path.stem)
def test_every_step_of_a_chain_was_measured(chain) -> None:
    used = {step["use"] for step in tomllib.loads(chain.read_text())["steps"].values()}
    assert used <= set(price.MEASURED)


def test_what_waits_for_nothing_runs_side_by_side() -> None:
    needs = {"a": set(), "b": {"a"}, "c": {"a"}, "d": {"b", "c"}}
    assert price.ends(needs, {"a": 1, "b": 10, "c": 3, "d": 2}) == {"a": 1, "b": 11, "c": 4, "d": 13}
