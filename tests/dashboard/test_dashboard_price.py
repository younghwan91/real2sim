"""What a run costs and how long it takes, said before it starts."""

from __future__ import annotations

import dataclasses
import tomllib

import pytest

from real2sim.core import PROJECT, discover, remote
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
    assert said.usd == said.at_most_usd == 0 and not said.runtimes
    assert 15 < said.seconds < 40  # 17 to 25 on several computers


def test_no_container_can_run_longer_than_the_price_allows() -> None:
    recipe = load(RECIPES / "domino.toml")
    said = price.of(recipe, DOMINO)
    assert set(said.runtimes) == {name for name, step in recipe.steps.items() if step.runtime.where == "modal"}
    for name, its in said.runtimes.items():
        assert set(its) == {"timeout_s"} and said.steps[name].seconds < its["timeout_s"], name
        assert said.steps[name].at_most_usd > its["timeout_s"] * remote.price(vars(recipe.steps[name].runtime)), name


def test_a_step_gets_the_time_that_a_long_clip_takes() -> None:
    recipe = load(RECIPES / "domino.toml")
    said, most = price.of(recipe, price.Clip(2400, (1280, 720))), recipe.steps["masks"].runtime.timeout_s
    assert said.steps["masks"].seconds > most and said.runtimes["masks"]["timeout_s"] > said.steps["masks"].seconds
    assert (
        price.rented(recipe.steps["masks"].runtime, 1e9).limit_s == most
    )  # where no recipe says otherwise the module's limit holds


def test_a_longer_film_costs_more_and_a_smaller_one_less() -> None:
    recipe = load(RECIPES / "domino.toml")
    long, small = (price.of(recipe, price.Clip(*clip)).usd for clip in ((480, (1280, 720)), (240, (640, 480))))
    assert long > 1.5 * price.of(recipe, DOMINO).usd > 1.5 * small


def test_a_crowd_of_things_gets_more_cores_and_a_long_clip_more_memory() -> None:
    """Each of them is followed by a process of its own, and all of them share the pictures."""
    few, many, crowd = (price.Clip(240, (1280, 720), things) for things in (2, 12, 60))
    assert price.room("things.track", few) == price.room("things.track", many) == {"cpu": 4, "memory_gb": 6}
    assert price.room("things.track", crowd) == {"cpu": 16, "memory_gb": 6}
    assert price.room("things.track", price.Clip(1440, (1280, 720), 2))["memory_gb"] == 9
    assert price.took("things.track", few) < price.took("things.track", many) < price.took("things.track", crowd) < 300
    assert price.took("segment.track", few) < price.took("segment.track", many)
    assert price.room("track.poses", many) == {}


def test_before_anybody_has_marked_a_thing_there_is_a_price_already() -> None:
    """A finder may find none, and the page says all the same what a run would cost."""
    none, one = (price.Clip(120, (1280, 720), things) for things in (0, 1))
    assert price.room("things.track", none) == price.room("things.track", one)
    assert 0 < price.took("things.track", none) < price.took("things.track", one)


def test_a_recipe_says_what_the_price_counts_on() -> None:
    recipe = load(RECIPES / "domino.toml")
    follows = dataclasses.replace(recipe.steps["track"].module, name="things.track")
    recipe.steps["track"] = dataclasses.replace(recipe.steps["track"], module=follows)
    said = price.of(recipe, price.Clip(240, (1280, 720), 40))
    room = {"cpu": 14, "memory_gb": 6}
    assert said.runtimes["track"] == room | {"timeout_s": said.steps["track"].limit_s}
    seconds = 5 + 0.2 * 240 * 40 / 14
    assert said.steps["track"].usd == pytest.approx(seconds * remote.price({"gpu": ""} | room))


def test_what_is_done_already_costs_nothing_again() -> None:
    recipe = load(RECIPES / "domino.toml")
    whole, left = price.of(recipe, DOMINO), price.of(recipe, DOMINO, kept={"film", "masks", "register", "track"})
    assert left.usd == pytest.approx(whole.usd - sum(whole.steps[name].usd for name in ("masks", "register", "track")))
    assert left.at_most_usd < whole.at_most_usd and left.seconds < whole.seconds - 200


@pytest.mark.parametrize("chain", ["rigid", "soft"])
def test_every_step_of_a_chain_was_measured(chain: str) -> None:
    used = {step["use"] for step in tomllib.loads((RECIPES / "chains" / f"{chain}.toml").read_text())["steps"].values()}
    assert used <= set(price.MEASURED)


def test_what_waits_for_nothing_runs_side_by_side() -> None:
    needs = {"a": set(), "b": {"a"}, "c": {"a"}, "d": {"b", "c"}}
    assert price.ends(needs, {"a": 1, "b": 10, "c": 3, "d": 2}) == {"a": 1, "b": 11, "c": 4, "d": 13}


def test_what_the_first_run_takes_besides_stands_in_one_place() -> None:
    assert price.FIRST["usd"] > 0 and price.FIRST["minutes"] > 0 and "first" not in price.MEASURED
