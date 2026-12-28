"""Which pictures of a simulation and of a crash are drawn. Nothing here draws."""

from types import SimpleNamespace

import numpy as np
import pytest

from real2sim.contract import Refused
from real2sim.render.modules import computed, simulated


def job(more: dict | None = None, **params: object) -> SimpleNamespace:
    """A film of 100 pictures a second, a touch at 0.02 s, and a course that ends 0.05 s after it."""
    given = {
        "course": SimpleNamespace(t=np.array([-0.03, 0.0, 0.05])),
        "impact": SimpleNamespace(since=lambda t: t - 0.02),
    } | (more or {})
    notes: dict[str, object] = {}
    return SimpleNamespace(
        load=given.get, inputs=given, params={"frames": None, "pick": None} | params, note=notes.update, notes=notes
    )


CAMERA = SimpleNamespace(t=np.arange(12) / 100)


def test_after_the_end_of_the_course_nothing_is_drawn() -> None:
    asked = job()
    assert computed(asked, CAMERA) == list(range(8)) and asked.notes == {"pictures_after_the_end": 4}
    assert computed(job(pick=[7, 0]), CAMERA) == [0, 7]
    for late in ({"pick": [3, 8]}, {"frames": [0, 11]}):
        with pytest.raises(Refused, match="course_too_short"):
            computed(job(**late), CAMERA)


def test_the_pictures_end_with_the_shorter_of_two_courses() -> None:
    assert computed(job({"ride": SimpleNamespace(t=np.array([-0.03, 0.03]))}), CAMERA) == list(range(6))


def test_a_film_begins_with_its_simulation() -> None:
    """What the video shows before that, somebody who brings a thing in, is not simulated."""
    rollout = {"rollout": SimpleNamespace(t=np.array([0.04, 0.05, 0.12]))}
    assert simulated(job(rollout), CAMERA) == list(range(4, 12))
    assert simulated(job(rollout, pick=[2, 7]), CAMERA) == [2, 7] and simulated(
        job(rollout, frames=[0, 5]), CAMERA
    ) == list(range(6))
