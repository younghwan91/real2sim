"""One drawn crash for all tests of the exam: its film, its channels, and the targets that the exam finds in it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import drawn_crash as drawn
import pytest

from real2sim.contract import Archive, Camera, Course, Impact, Structure, Tracks, call
from real2sim.crash.exam.modules import watch


@dataclass(frozen=True)
class Drawn:
    """What happened, and the folders of what the exam gets."""

    car: Structure
    impact: Impact
    course: Course
    camera: Camera
    tracks: Tracks
    inputs: dict[str, Path]


@pytest.fixture(scope="session")
def crash(tmp_path_factory: pytest.TempPathFactory) -> Drawn:
    folder = tmp_path_factory.mktemp("crash")
    car, impact = drawn.car(), drawn.impact()
    course = drawn.course(car, impact)
    clip, camera = drawn.film(car, course, impact, folder)
    given = {"clip": clip, "camera": camera, "structure": car, "impact": impact, "appearance": drawn.hall()}
    given["channels"] = Archive(file=drawn.channels(course, folder))
    for name, artifact in given.items():
        artifact.save(folder / name)
    inputs = {name: folder / name for name in given}
    job = call(watch, {name: inputs[name] for name in ("clip", "impact")}, folder / "watch")
    inputs["tracks"] = job.outputs["tracks"]
    return Drawn(car, impact, course, camera, Tracks.load(inputs["tracks"]), inputs)
