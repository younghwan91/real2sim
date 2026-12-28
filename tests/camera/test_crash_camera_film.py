"""`crash.camera.solve` on drawn films of the real car model, whose truth is known, in other paints, without stickers, and where it has to refuse.

uv run pytest -m slow tests/camera        # 20 minutes on four cores; the zip of the car, 11 MB, is fetched
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from real2sim.car.modules import read
from real2sim.contract import Archive, Camera, Clip, Course, Impact, Job, Refused, Structure, call, geom, media
from real2sim.core import clips
from real2sim.crash import drawing, modules
from real2sim.crash.camera.modules import solve

pytestmark = pytest.mark.slow
FREE = [0, 18]
WALL = {"width": 2.143, "height": 1.225, "above": 0.153, "sheet": 0.019, "depth": 0.5}
PAINTS = {"red": None, "white": (0.86, 0.87, 0.88), "silver": (0.55, 0.57, 0.60), "black": (0.035, 0.035, 0.04)}


@pytest.fixture(scope="session")
def truth(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`structure`, and the true `camera`, `impact` and `course`, one folder each."""
    model = next(file for file in clips.files("nhtsa-yaris-5677") if "toyota-yaris" in file.name)
    if problems := clips.fetch([model]):
        pytest.skip(problems[0])
    folder = tmp_path_factory.mktemp("truth")
    Archive(model.path).save(folder / "deck")
    call(read, {"deck": folder / "deck"}, folder)
    call(modules.staged, {"structure": folder / "structure"}, folder, {"pictures": 60})
    call(modules.mock, {"structure": folder / "structure", "impact": folder / "impact"}, folder, {"rows_hz": 500.0})
    return folder


Film = Callable[..., Path]


@pytest.fixture(scope="session")
def film(truth: Path, tmp_path_factory: pytest.TempPathFactory) -> Film:
    """A clip of the first pictures, in a paint, with stickers or without."""

    def draw(paint: str = "red", stickers: bool = True, pictures: int = 19) -> Path:
        folder = tmp_path_factory.mktemp("film")
        camera, impact, course = (kind.load(truth / kind.TYPE) for kind in (Camera, Impact, Course))
        with pytest.MonkeyPatch.context() as patch:
            if PAINTS[paint]:
                patch.setitem(drawing.COLOURS, "paint", PAINTS[paint])
            drawn = drawing.Drawing(Structure.load(truth / "structure"), course, impact, camera, 5)
            if not stickers:
                patch.setattr(drawn.marks, "at", lambda x, t: (np.empty((0, 4, 3)), np.empty((0, 3))))
            clean = [drawn.at(float(impact.since(t))) for t in camera.t[:pictures]]
            drawn.canvas.close()
        return stored(folder, clean, camera)

    return draw


def stored(folder: Path, pictures: list[np.ndarray], camera: Camera) -> Path:
    folder.mkdir(exist_ok=True)
    grain = np.random.default_rng(0)
    noisy = (np.clip(p + grain.normal(0, 1.5, (*p.shape[:2], 1)), 0, 255).round().astype(np.uint8) for p in pictures)
    media.write_video(folder / "film.mp4", noisy, 10.0)
    height, width = pictures[0].shape[:2]
    Clip(folder / "film.mp4", (width, height), camera.t[: len(pictures)]).save(folder / "clip")
    return folder / "clip"


def solved(truth: Path, clip: Path, out: Path, *, ahead: float = 0.06, aside: float = -0.04, free: list = FREE) -> Job:
    """With a camera that somebody measured wrongly by these metres."""
    camera, impact = Camera.load(truth / "camera"), Impact.load(truth / "impact")
    stands = {
        "from_wall": impact.obstacle.T_world[0][3] + ahead, "beside": impact.T_world_car[1, 3] + aside,
        "above": camera.T()[2, 3] + 0.03, "sigma": 0.04, "f_px": 1750.0,
    }  # fmt: skip
    params = {"stands": stands, "wall": WALL, "free": free, "end_s": 0.1}
    return call(solve, {"clip": clip, "structure": truth / "structure"}, out, params)


def check(truth: Path, job: Job, out: Path) -> None:
    """Every number lies where its sigma allows, and the car lies on the picture."""
    camera, impact, true_camera, true = (
        kind.load(folder / kind.TYPE) for folder in (out, truth) for kind in (Camera, Impact)
    )
    notes = job.notes
    assert notes["trust"].startswith("yes"), notes["trust"]
    pairs = [(impact.speed, true.speed), (impact.touch_s, true.touch_s)]
    pairs += [*zip(impact.stance.sink, true.stance.sink), *zip(impact.stance.flat, true.stance.flat)]
    for found, its in pairs:
        assert abs(found.value - its.value) < 3 * found.sigma, (found, its.value)
    assert abs(camera.K[0, 0] - true_camera.K[0, 0]) < 3 * notes["f_sigma"]
    assert abs(impact.T_world_car[1, 3] - true.T_world_car[1, 3]) < 3 * notes["y_sigma"]
    assert impact.speed.sigma < 0.003 * impact.speed.value and impact.touch_s.sigma < 0.0005

    nodes = Structure.load(truth / "structure").nodes[::97].astype(float)
    for t in camera.t[[0, FREE[1]]]:
        placed = [
            cam.project(
                geom.transform(told.T_world_car, nodes) + told.ahead() * told.speed.value * float(told.since(t))
            )
            for cam, told in ((camera, impact), (true_camera, true))
        ]
        assert np.nanmedian(np.linalg.norm(placed[0][0] - placed[1][0], axis=1)) < 1.7


@pytest.mark.parametrize("paint", PAINTS)
def test_the_truth_comes_out_in_every_paint(truth: Path, film: Film, tmp_path: Path, paint: str) -> None:
    check(truth, solved(truth, film(paint), tmp_path), tmp_path)


def test_a_car_without_stickers_is_followed_by_its_own_lines(truth: Path, film: Film, tmp_path: Path) -> None:
    check(truth, solved(truth, film(stickers=False), tmp_path), tmp_path)


def test_a_film_of_half_the_size_is_measured_when_it_is_enlarged(truth: Path, film: Film, tmp_path: Path) -> None:
    camera = Camera.load(truth / "camera")
    small = [
        cv2.resize(picture, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for picture in Clip.load(film()).read()
    ]
    half = stored(tmp_path / "small", small, camera)
    large = [cv2.resize(picture, camera.size, interpolation=cv2.INTER_CUBIC) for picture in Clip.load(half).read()]
    check(truth, solved(truth, stored(tmp_path / "large", large, camera), tmp_path), tmp_path)


def test_a_camera_that_was_measured_a_metre_wrong_is_refused_or_found(truth: Path, film: Film, tmp_path: Path) -> None:
    """It may refuse, it may say that it does not trust itself, but it never tells a wrong number with confidence."""
    try:
        job = solved(truth, film(), tmp_path, ahead=0.9, aside=-1.0)
    except Refused as refused:
        assert refused.code in ("lost", "bad_fit", "loose", "no_wall", "no_speed")
    else:
        if job.notes["trust"].startswith("yes"):
            check(truth, job, tmp_path)


def test_a_car_that_touches_already_is_refused(truth: Path, film: Film, tmp_path: Path) -> None:
    with pytest.raises(Refused, match="touches|bad_fit"):
        solved(truth, film(pictures=26), tmp_path, free=[0, 25])


def test_a_camera_that_moves_is_refused(truth: Path, film: Film, tmp_path: Path) -> None:
    clip = Clip.load(film())
    shaken = [np.roll(picture, k // 5, axis=1) for k, picture in enumerate(clip.read())]
    with pytest.raises(Refused, match="moving_camera"):
        solved(truth, stored(tmp_path / "shaken", shaken, Camera.load(truth / "camera")), tmp_path)


def test_an_empty_hall_is_refused(truth: Path, film: Film, tmp_path: Path) -> None:
    camera, impact, course = (kind.load(truth / kind.TYPE) for kind in (Camera, Impact, Course))
    drawn = drawing.Drawing(Structure.load(truth / "structure"), course, impact, camera)
    empty = drawn.empty()
    drawn.canvas.close()
    with pytest.raises(Refused, match="lost|no_speed|still_car"):
        solved(truth, stored(tmp_path / "empty", [empty] * 19, camera), tmp_path)
