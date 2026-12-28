"""A film of a crash whose truth is known, and the steps of the chain on it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import crash_toys
import numpy as np
import pytest

from real2sim.contract import Camera, Clip, Course, Frames, Impact, Refused, Report, Structure, call, geom
from real2sim.core import PROJECT, runner
from real2sim.core.discover import discover
from real2sim.core.recipe import load
from real2sim.core.store import Store
from real2sim.crash import canvas, modules
from real2sim.ingest.modules import clip as ingest
from real2sim.synth.against import against

SMALL = {"size": [480, 320], "pictures": 60}


@pytest.fixture(scope="module")
def film(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`structure`, `camera`, `impact`, `course`, `frames` and `clip` of a drawn crash, one folder each."""
    folder = tmp_path_factory.mktemp("film")
    crash_toys.car().save(folder / "structure")

    def step(module, params: dict, **inputs: str) -> None:
        call(module, {name: folder / name for name in module.inputs}, folder, params)

    step(modules.staged, SMALL)
    step(modules.mock, {"rows_hz": 500.0})
    step(modules.draw, {})
    step(modules.filmed, {})
    return folder


def test_the_wall_stands_where_the_car_is_at_the_touch(film: Path) -> None:
    car, impact, camera = Structure.load(film / "structure"), Impact.load(film / "impact"), Camera.load(film / "camera")
    face = impact.obstacle.T_world[0][3]
    before, after = (impact.before(car, float(impact.since(t)))[:, 0].max() for t in camera.t[[21, 22]])
    assert before < face == after and face - before == pytest.approx(15.65 * 0.0003, abs=1e-6)
    nose, tail = (impact.T_world_car[:3, :3] @ [x, 0, 0] for x in (0, -4))
    assert nose[2] - tail[2] == pytest.approx(4 * 0.027 / 2.5, rel=0.01)
    assert impact.before(car, 0.0)[:, 2].min() == 0


def test_a_picture_shows_every_thing_where_the_camera_sees_it(film: Path) -> None:
    """The lamp is grey on a red car: the middle of its pixels lies where its nodes are projected to."""
    car, impact, camera, course = (kind.load(film / kind.TYPE) for kind in (Structure, Impact, Camera, Course))
    frames = Frames.load(film / "frames")
    lamp = car.nodes_of(car.rows("headlightl"))
    for number in (0, 10, 20):
        t = float(impact.since(camera.t[number]))
        pixels, _ = camera.project(course.nodes(t, lamp))
        grey = np.argwhere(frames.read(number, number + 1)[0][..., 1] > 90)[:, ::-1] + 0.5
        near = grey[np.abs(grey - pixels.mean(0)).max(1) < 18]
        middle = (pixels.min(0) + pixels.max(0)) / 2
        np.testing.assert_allclose((near.min(0) + near.max(0)) / 2, middle, atol=0.6)
        seen = np.ptp(pixels, axis=0) - 2 * canvas.GAP  # its rim is dark
        np.testing.assert_allclose(np.ptp(near, axis=0) + 1, seen, atol=1.5)


def test_what_broke_away_is_not_drawn(film: Path) -> None:
    from real2sim.crash.drawing import Drawing

    car, impact, camera, course = (kind.load(film / kind.TYPE) for kind in (Structure, Impact, Camera, Course))
    course.gone[:] = 0.0
    drawing = Drawing(car, course, impact, camera)
    np.testing.assert_array_equal(drawing.at(0.01), drawing.empty())
    assert (drawing.at(-0.01) != drawing.empty()).any()
    drawing.canvas.close()


def test_the_pictures_end_with_the_course(film: Path, tmp_path: Path) -> None:
    given = {name: film / name for name in ("structure", "impact", "camera")}
    course = Course.load(film / "course")
    short = replace(course, t=course.t[:20], move=course.move[:20])
    short.save(tmp_path / "course")
    call(modules.draw, given | {"course": tmp_path / "course"}, tmp_path)
    impact, frames = Impact.load(film / "impact"), Frames.load(tmp_path / "frames")
    assert 0 <= short.t[-1] - impact.since(frames.t[-1]) < 0.001
    with pytest.raises(Refused, match="course_too_short"):
        call(modules.draw, given | {"course": tmp_path / "course"}, tmp_path, {"pick": [59]})


def test_the_film_is_stored_slowly_and_gets_its_clock_back(film: Path, tmp_path: Path) -> None:
    stored = Clip.load(film / "clip")
    assert (len(stored), stored.fps) == (60, 10)
    call(
        ingest,
        {"clip": film / "clip"},
        tmp_path,
        {"rate_hz": 1000.0, "duration_s": 0.05, "still_in": [[30, 280, 200, 318]]},
    )
    clip = Clip.load(tmp_path / "clip")
    assert len(clip) == 50
    np.testing.assert_allclose(clip.t, Camera.load(film / "camera").t[:50])


def test_what_a_step_gets_wrong_is_found(film: Path, tmp_path: Path) -> None:
    impact, course = Impact.load(film / "impact"), Course.load(film / "course")
    at = impact.T_world_car @ geom.pose_to_mat(np.zeros(3), geom.rotvec_to_quat([0, 0, 0.01]))
    at[:3, 3] += [0.01, 0, -0.003]
    faster = replace(impact.speed, value=1.02 * impact.speed.value, sigma=0.1)
    later = replace(impact.touch_s, value=impact.touch_s.value + 0.0005)
    replace(impact, T_world_car=at, speed=faster, touch_s=later).save(tmp_path / "impact")
    replace(course, x0=course.x0 + np.float32([0.02, 0, 0])).save(tmp_path / "course")
    pairs = {f"true_{kind}": film / kind for kind in ("impact", "course")}
    call(against, pairs | {f"made_{kind}": tmp_path / kind for kind in ("impact", "course")}, tmp_path / "out")
    found = Report.load(tmp_path / "out" / "report").metrics
    for name, value in {
        "impact/car_off_mm_x": 10, "impact/car_off_mm_z": -3, "impact/car_turned_deg_z": 0.573, "impact/speed_off_percent": 2,
        "impact/speed_off_percent_in_sigmas": 3.13, "impact/touch_off_ms": 0.5, "impact/wall_off_mm": 0,
        "impact/sink_off_mm_rear": 0, "course/nodes_off_mm_median": 20,
    }.items():  # fmt: skip
        assert found[name] == pytest.approx(value, abs=0.01), name


def test_the_whole_chain_runs_on_a_made_up_crash(tmp_path: Path) -> None:
    """`recipes/mock-crash.toml` with a car of seven plates in the place of the real one, and small pictures."""
    crash_toys.archive(tmp_path)
    (tmp_path / "small.toml").write_text(f"""
extends = "{PROJECT}/recipes/mock-crash.toml"
[inputs]
model = "plates.zip"
[facts]
seconds = 0.06
still_in = [[30, 280, 200, 318]]
event = [18, 24]
sheet = [0, 30, 59]
[steps.staged]
params = {{ size = [480, 320], pictures = 60 }}
[steps.drawn] # nothing is measured in it, for a camera is found by a whole car and not by seven plates
params = {{ fine = 2 }}
[steps.camera]
use = false
[steps.engine]
inputs = {{ impact = "staged" }}
[steps.frames]
inputs = {{ impact = "staged", camera = "staged" }}
[steps.compare]
inputs = {{ impact = "staged" }}
[steps.against]
inputs = {{ made_impact = "staged", made_camera = "staged" }}
""")
    discover()
    record = runner.run(load(tmp_path / "small.toml"), Store(tmp_path / "store"), tmp_path / "run", say=lambda _: None)
    assert record["status"] == "done", {n: row.get("error") or row.get("refusal") for n, row in record["steps"].items()}
    read, meant = Structure.load(tmp_path / "run/artifacts/car.structure"), crash_toys.car()
    np.testing.assert_allclose(read.nodes, meant.nodes, atol=1e-6)
    np.testing.assert_array_equal(read.shells, meant.shells)
    assert [part.name for part in read.parts] == list(crash_toys.PARTS)
    assert [axle.parts for axle in read.axles] == [axle.parts for axle in meant.axles]
    np.testing.assert_allclose([axle.place for axle in read.axles], [axle.place for axle in meant.axles])
    assert Report.load(tmp_path / "run/artifacts/compare.report").metrics["right/frames"] == 60
    assert Report.load(tmp_path / "run/artifacts/against.report").metrics["course/nodes_off_mm_95th"] == 0
    assert (tmp_path / "run/show.mp4").exists()
    assert any("no result" in text for text in record["steps"]["compare"]["terms"])
