"""What is said to happen in scenes in which things slide, bounce, roll and stand on each other, and nothing falls over like a domino."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from real2sim.contract import Rollout, load_engine
from real2sim.dashboard.tries.changes import Case
from real2sim.dashboard.tries.measures import Ruler
from real2sim.synth.truth import Truth

NAMES = {
    "ball": {"en": "rubber ball", "ko": "고무 공"},
    "box": {"en": "wooden box", "ko": "나무 상자"},
    "can": {"en": "can", "ko": "캔"},
    "bracket": {"en": "bracket", "ko": "받침"},
    "pusher": {"en": "pusher", "ko": "밀대"},
}


class Scene:
    """A drawn scene whose film is its true motion."""

    def __init__(self, truth: Truth) -> None:
        self.case = Case(*(truth.load(name) for name in ("scene", "params", "assets")), NAMES)
        self.run: Rollout = truth.load("rollout")
        self.ruler = Ruler(self.case, truth.load("camera"), truth.load("poses"))

    def facts(self, run: Rollout | None = None) -> dict[str, dict[str, Any]]:
        return {fact["id"]: fact for fact in self.ruler.facts(run or self.run, self.case, self.run)}

    def with_numbers(self, **numbers: float) -> Rollout:
        engine = load_engine("mujoco", self.case.scene, self.case.params, threads=1)
        return engine.run([{f"/pairs/{name}": value for name, value in numbers.items()}])[0]


@pytest.fixture(scope="module")
def bounce(truth_slide_bounce: Truth) -> Scene:
    return Scene(truth_slide_bounce)


@pytest.fixture(scope="module")
def push(truth_stack_push: Truth) -> Scene:
    return Scene(truth_stack_push)


@pytest.fixture(scope="module")
def domino(truth_domino: Truth) -> Scene:
    return Scene(truth_domino)


def test_how_far_a_thing_slides(bounce: Scene) -> None:
    [fact] = [fact for name, fact in bounce.facts().items() if name.startswith("travels")]
    way = bounce.run.pos["box"][-1] - bounce.run.pos["box"][0]
    assert fact["id"] == "travels:box" and fact["unit"] == "m"  # the ball comes down where it was let go
    assert fact["value"] == pytest.approx(np.hypot(*way[:2]), abs=2e-3) and fact["value"] > 0.15
    assert fact["real"] == pytest.approx(fact["value"], abs=2e-3) and fact["original"] == fact["value"]
    assert fact["say"]["ko"] == "나무 상자가 간 거리"
    grippy = bounce.facts(bounce.with_numbers(**{"box__support:friction": 0.6}))["travels:box"]
    assert grippy["value"] < 0.6 * fact["value"] == pytest.approx(0.6 * grippy["original"])


def test_the_way_begins_when_the_film_first_sees_the_thing(bounce: Scene, truth_slide_bounce: Truth) -> None:
    """What comes in from outside the picture is not seen from the start; the run knows more, and would seem to go further."""
    seen = truth_slide_bounce.load("poses")
    pos, quat = seen.pos["box"].copy(), seen.quat["box"].copy()
    pos[:4], quat[:4] = np.nan, np.nan
    late = dataclasses.replace(seen, pos=seen.pos | {"box": pos}, quat=seen.quat | {"box": quat})
    ruler = Ruler(bounce.case, truth_slide_bounce.load("camera"), late)
    [fact] = [fact for fact in ruler.facts(bounce.run, bounce.case, bounce.run) if fact["id"] == "travels:box"]
    assert fact["value"] == pytest.approx(fact["real"], abs=2e-3)
    assert fact["value"] < bounce.facts()["travels:box"]["value"] - 0.03


def test_what_the_film_shows_before_the_simulation_begins_counts_nowhere(
    bounce: Scene, truth_slide_bounce: Truth
) -> None:
    """A thing that somebody rolls into the picture is simulated only from when nobody holds it any more."""
    begun = 0.1
    later = bounce.run.t >= begun
    run = dataclasses.replace(
        bounce.run, t=bounce.run.t[later], overlap=bounce.run.overlap[later],
        pos={i: x[later] for i, x in bounce.run.pos.items()}, quat={i: x[later] for i, x in bounce.run.quat.items()},
    )  # fmt: skip
    case = dataclasses.replace(bounce.case, scene=dataclasses.replace(bounce.case.scene, t0=begun))
    ruler = Ruler(case, truth_slide_bounce.load("camera"), truth_slide_bounce.load("poses"))
    [fact] = [fact for fact in ruler.facts(run, case, run) if fact["id"] == "travels:box"]
    assert fact["value"] == pytest.approx(fact["real"], abs=2e-3)
    assert fact["real"] < bounce.facts()["travels:box"]["real"] - 0.03


def test_when_a_thing_lands_and_how_high_it_bounces(bounce: Scene) -> None:
    facts = bounce.facts()
    touch = next(c["t"] for c in bounce.run.contacts if {c["a"], c["b"]} == {"ball", "support"})
    assert facts["lands"]["value"] == touch and facts["lands"]["real"] is None  # nobody sees a touch in a film
    assert facts["lands"]["say"] == {"en": "The rubber ball lands", "ko": "고무 공이 바닥에 닿음"}
    z = bounce.run.pos["ball"][:, 2]
    fall = z[bounce.run.t > touch + 0.02]  # after it has left the table
    high = fact_of(facts, "bounces:ball")
    assert high["value"] == pytest.approx(fall.max() - z.min(), abs=3e-3) and high["value"] > 0.05
    assert high["real"] == pytest.approx(high["value"], abs=3e-3)
    dead = bounce.facts(bounce.with_numbers(**{"ball__support:restitution": 0.0}))
    assert dead["bounces:ball"]["value"] < 5e-3 < dead["bounces:ball"]["original"]


def fact_of(facts: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    assert name in facts, sorted(facts)
    return facts[name]


def test_a_fast_camera_sees_the_same_things_happen(bounce: Scene, truth_slide_bounce: Truth) -> None:
    """0.4 s with 1000 pictures a second. The detectors count as one looks at it: at the pace of the scene its last 0.2 s would be its end."""
    short = bounce.run.t <= 0.4
    cut = dataclasses.replace(
        bounce.run, t=bounce.run.t[short], overlap=bounce.run.overlap[short],
        pos={i: x[short] for i, x in bounce.run.pos.items()}, quat={i: x[short] for i, x in bounce.run.quat.items()},
    )  # fmt: skip
    camera = dataclasses.replace(truth_slide_bounce.load("camera"), t=np.arange(400) / 1000)
    facts = {fact["id"]: fact["value"] for fact in Ruler(bounce.case, camera, None).facts(cut, bounce.case, cut)}
    box, ball = cut.pos["box"], cut.pos["ball"][:, 2]
    assert facts["travels:box"] == pytest.approx(np.hypot(*(box[-1] - box[0])[:2]), abs=3e-3)
    assert facts["lands"] == pytest.approx(0.2026, abs=1e-3)  # said in the time of the scene
    assert facts["bounces:ball"] == pytest.approx(ball[cut.t > 0.22].max() - ball.min(), abs=2e-3)
    assert "rests" not in facts and "moves" not in facts


def test_what_only_begins_to_tip_does_not_rest(truth_slow: Truth) -> None:
    """The film ends while the first block leans: in slow motion it hardly moves, and it is no thing at rest for that."""
    scene = Scene(truth_slow)
    facts = scene.facts()
    assert facts["touches"]["value"] == pytest.approx(0.30, abs=0.02) and "rests" not in facts
    late = dataclasses.replace(scene.run, t=scene.run.t + 0.02)  # so it is elsewhere until the end of the film
    assert scene.ruler.from_film(late, scene.case)["way"] > 0


def test_a_push_is_timed_by_the_clock_of_the_scene(push: Scene, truth_stack_push: Truth) -> None:
    camera = dataclasses.replace(truth_stack_push.load("camera"), t=np.arange(600) / 1000)
    seen = {fact["id"]: fact for fact in Ruler(push.case, camera, None).facts(push.run, push.case, push.run)}
    slowly = push.facts()
    assert seen["moves"]["value"] == pytest.approx(slowly["moves"]["value"], abs=0.035)
    assert seen["touches"]["value"] == slowly["touches"]["value"]


def test_what_stands_on_something_at_the_end(push: Scene) -> None:
    facts = push.facts()
    assert [fact_of(facts, "on_top")[key] for key in ("value", "real", "original")] == [
        1,
        1,
        1,
    ]  # the can on the bracket
    can = push.run.pos["can"].copy()
    can[-60:, 2] -= 0.0105  # it has slid off
    off = dataclasses.replace(push.run, pos=push.run.pos | {"can": can + [0.3, 0.0, 0.0]})
    assert push.facts(off)["on_top"]["value"] == 0


def test_two_that_meet_are_named(bounce: Scene) -> None:
    met = {"t": 0.5, "a": "ball", "b": "box"}
    other = dataclasses.replace(bounce.run, contacts=[*bounce.run.contacts, met])
    facts = {fact["id"]: fact for fact in bounce.ruler.facts(bounce.run, bounce.case, other)}
    assert facts["touches"]["say"] == {
        "en": "The rubber ball and the wooden box meet",
        "ko": "고무 공과 나무 상자가 처음 닿음",
    }
    assert facts["touches"]["value"] is None and facts["touches"]["original"] == 0.5  # these two, not any two


def test_what_moves_from_the_start_is_no_event(bounce: Scene, push: Scene) -> None:
    assert "moves" not in bounce.facts() and "moves" in push.facts()


def test_dominoes_have_the_facts_they_had(domino: Scene) -> None:
    assert list(domino.facts()) == ["touches", "moves", "fall", "first_falls", "last_falls", "rests"]


def test_the_only_one_that_falls_is_named(domino: Scene) -> None:
    """The film shows how the red block falls, and all others stand still."""
    others = [i for i, role in domino.case.scene.roles.items() if role == "dynamic" and i != "red"]
    still = lambda table: {i: x[:1].repeat(len(x), 0) if i in others else x for i, x in table.items()}
    run = dataclasses.replace(domino.run, pos=still(domino.run.pos), quat=still(domino.run.quat))
    alone = Ruler(
        dataclasses.replace(domino.case, names={"red": {"en": "red block", "ko": "빨간색 블록"}}),
        domino.ruler.camera,
        None,
    )
    facts = {fact["id"]: fact for fact in alone.facts(run, alone.was, run)}
    assert facts["first_falls"]["say"] == {"en": "The red block falls over", "ko": "빨간색 블록이 쓰러짐"}
    assert facts["fall"]["value"] == 1 and "last_falls" not in facts


def test_who_is_farthest_from_the_film(bounce: Scene) -> None:
    aside = dataclasses.replace(bounce.run, pos=bounce.run.pos | {"box": bounce.run.pos["box"] + [0.02, 0.0, 0.0]})
    far = bounce.ruler.from_film(aside, bounce.case)
    assert max(far["ways"], key=far["ways"].get) == "box" and far["ways"]["box"] == pytest.approx(0.02, abs=1e-3)
    assert far["way"] == pytest.approx(np.mean(list(far["ways"].values())), rel=0.05)
