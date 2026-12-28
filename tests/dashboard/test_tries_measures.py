"""How far a run is from the film and from the scene as it was, with the project's own detectors."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from real2sim.contract import Rollout, load_engine
from real2sim.dashboard.tries.asked import plain
from real2sim.dashboard.tries.changes import Case, changed
from real2sim.dashboard.tries.measures import Ruler
from real2sim.synth.truth import Truth

RIGHT = np.array([1.0, 0.0, 0.0])  # the camera looks along +y, so this is to the right in the picture


@pytest.fixture(scope="module")
def case(truth_domino: Truth) -> Case:
    return Case(*(truth_domino.load(name) for name in ("scene", "params", "assets")), {})


@pytest.fixture(scope="module")
def run(case: Case) -> Rollout:
    return load_engine("mujoco", case.scene, case.params, threads=1).run([{}])[0]


@pytest.fixture(scope="module")
def ruler(truth_domino: Truth, case: Case) -> Ruler:
    return Ruler(case, truth_domino.load("camera"), truth_domino.load("poses"))


def shifted(run: Rollout, by: np.ndarray, only: str | None = None) -> Rollout:
    return dataclasses.replace(run, pos={i: x + by * (only in (None, i)) for i, x in run.pos.items()})


def test_the_true_scene_is_near_its_film(ruler: Ruler, run: Rollout, case: Case) -> None:
    far = ruler.from_film(run, case)
    assert far["way"] < 1e-3 and far["rest"] < 1e-3  # m: the film was drawn from this very motion


def test_so_far_aside_is_so_far_from_the_film(ruler: Ruler, run: Rollout, case: Case) -> None:
    far = ruler.from_film(shifted(run, 0.010 * RIGHT), case)
    assert far["way"] == pytest.approx(0.010, abs=5e-4) and far["rest"] == pytest.approx(0.010, abs=5e-4)
    before = ruler.from_film(run, case)["things"]
    alone = ruler.from_film(shifted(run, 0.012 * RIGHT, only="blue"), case)["things"]
    assert alone.pop("blue") == pytest.approx(0.012, abs=1e-3) and before.pop("blue") < 2e-3
    assert alone == before


def test_what_flies_out_of_the_picture_counts(ruler: Ruler, run: Rollout, case: Case) -> None:
    """Whoever leaves out what is gone rewards a run that throws a block away."""
    far = ruler.from_film(shifted(run, 3.0 * RIGHT, only="purple"), case)
    assert far["things"]["purple"] > 2 and far["rest"] > 0.3


def test_too_late_is_far_even_when_all_ends_right(ruler: Ruler, run: Rollout, case: Case) -> None:
    far = ruler.from_film(dataclasses.replace(run, t=run.t + 0.1), case)
    assert far["way"] > 5 * ruler.from_film(run, case)["way"]
    assert far["rest"] == pytest.approx(ruler.from_film(run, case)["rest"], abs=1e-3)


def test_against_the_scene_as_it_was(ruler: Ruler, run: Rollout, case: Case) -> None:
    other = shifted(
        run, np.array([0.0, 0.02, 0.0])
    )  # away from the camera: the film hardly shows it, the engine knows it
    each = dict.fromkeys(run.pos.keys() - {"stick"}, 0)
    nothing = {"way": 0, "rest": 0, "ways": each, "things": each}
    assert ruler.apart(run, case, run) == nothing
    assert ruler.apart(other, case, run)["rest"] == pytest.approx(0.02, abs=1e-4)


def test_what_happens_and_when(ruler: Ruler, run: Rollout, case: Case) -> None:
    facts = {fact["id"]: fact for fact in ruler.facts(run, case, run)}
    assert facts["touches"]["value"] == pytest.approx(next(c["t"] for c in run.contacts if "stick" in (c["a"], c["b"])))
    assert facts["touches"]["real"] is None  # nobody sees a touch in a film, only what comes of it
    for name in ("moves", "first_falls", "last_falls"):
        assert facts[name]["value"] == pytest.approx(facts[name]["real"], abs=0.05)
        assert facts[name]["value"] == facts[name]["original"]
    assert facts["fall"]["value"] == facts["fall"]["real"] == 6
    assert facts["moves"]["value"] < facts["first_falls"]["value"] < facts["last_falls"]["value"]
    assert all(set(fact["say"]) == {"en", "ko"} and set(fact["measured_by"]) == {"en", "ko"} for fact in facts.values())


def test_nothing_falls_is_a_number_as_well(ruler: Ruler, run: Rollout, case: Case) -> None:
    stands = dataclasses.replace(
        run,
        pos={i: x[:1].repeat(len(x), 0) for i, x in run.pos.items()},
        quat={i: x[:1].repeat(len(x), 0) for i, x in run.quat.items()},
    )
    facts = {fact["id"]: fact for fact in ruler.facts(stands, case, run)}
    assert (facts["fall"]["value"], facts["fall"]["real"]) == (0, 6) and facts["first_falls"]["value"] is None
    alone = Ruler(case, ruler.camera, None)
    assert "fall" not in {fact["id"] for fact in alone.facts(stands, case, stands)}


def test_without_anything_from_outside_the_first_two_that_meet_count(
    ruler: Ruler, run: Rollout, case: Case, tmp_path
) -> None:
    alone = changed(case, plain({"things": {"stick": {"gone": True}}}, case), tmp_path)
    stood, met = {"t": 0.001, "a": "blue", "b": "green"}, {"t": 0.7, "a": "pink", "b": "red"}
    meet = dataclasses.replace(run, contacts=[{"t": 0.0, "a": "blue", "b": "support"}, stood, met])
    own = Ruler(alone, ruler.camera, ruler.followed)
    [touch] = [fact for fact in own.facts(meet, alone, meet) if fact["id"] == "touches"]
    assert touch["value"] == 0.7  # what stood together from the start did not meet


def test_things_that_came_or_went_do_not_stop_the_measuring(ruler: Ruler, run: Rollout, case: Case, tmp_path) -> None:
    ball = {"id": "ball_1", "kind": "ball", "size_m": [0.02], "pos": [0.0, 0.7, 0.1]}
    other = changed(case, plain({"things": {"yellow": {"gone": True}}, "added": [ball]}, case), tmp_path)
    made = load_engine("mujoco", other.scene, other.params, threads=1).run([{}])[0]
    assert set(ruler.from_film(made, other)["things"]) == {"purple", "blue", "green", "pink", "red"}
    assert set(ruler.apart(made, other, run)["things"]) == {"purple", "blue", "green", "pink", "red"}
    assert ruler.facts(made, other, run)


def test_a_run_that_is_shorter_than_the_film_is_measured_as_far_as_it_goes(
    ruler: Ruler, run: Rollout, case: Case
) -> None:
    half = run.t <= 1.0
    cut = dataclasses.replace(
        run, t=run.t[half], overlap=run.overlap[half],
        pos={i: x[half] for i, x in run.pos.items()}, quat={i: x[half] for i, x in run.quat.items()},
    )  # fmt: skip
    far = ruler.from_film(cut, case)
    assert far["way"] < 1e-3 and far["rest"] is None


def test_a_run_from_the_middle_is_measured_from_there_on(ruler: Ruler, run: Rollout, case: Case) -> None:
    late = run.t >= 1.0
    cut = dataclasses.replace(
        run, t=run.t[late], overlap=run.overlap[late], contacts=[c for c in run.contacts if c["t"] > 1.0],
        pos={i: x[late] for i, x in run.pos.items()}, quat={i: x[late] for i, x in run.quat.items()},
    )  # fmt: skip
    far, facts = ruler.from_film(cut, case), {fact["id"]: fact for fact in ruler.facts(cut, case, run)}
    assert far["way"] < 1e-3 and far["rest"] == ruler.from_film(run, case)["rest"]
    assert facts["rests"]["value"] == pytest.approx(facts["rests"]["original"], abs=0.05)
    assert "first_falls" not in facts and "fall" not in facts  # some lay there already


def test_a_film_in_which_nothing_was_followed(truth_domino: Truth, run: Rollout, case: Case) -> None:
    blind = Ruler(case, truth_domino.load("camera"), None)
    assert blind.from_film(run, case) is None
    assert blind.facts(run, case, run)[0]["real"] is None


def test_luck_is_what_a_hair_changes(ruler: Ruler, case: Case) -> None:
    engine = load_engine("mujoco", case.scene, case.params, threads=1)
    luck = ruler.luck(engine.run, case.params, runs=4)
    assert 0 < luck["way"] < 0.005 and 0 < luck["rest"] < 0.010


def test_nobody_knows_the_luck_of_an_end_that_the_film_does_not_show(ruler: Ruler, run: Rollout, case: Case) -> None:
    """Everything that moves leaves the picture. JSON has no NaN: the page would get no answer any more."""
    gone = {i: np.r_[state[:-1], 2] for i, state in ruler.followed.state.items()}
    away = Ruler(case, ruler.camera, dataclasses.replace(ruler.followed, state=gone))
    luck = away.luck(lambda starts: [run] * len(starts), case.params, runs=2)
    assert luck["way"] > 0 and luck["rest"] is None
