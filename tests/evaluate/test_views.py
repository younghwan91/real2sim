"""The film for people of a crash: every camera's pair on one clock, which starts at the first touch."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Clip, Course, Frames, Impact, Obstacle, Quantity, Refused, call, media
from real2sim.evaluate import views as shown
from real2sim.evaluate.modules import views

W, H, N, TOUCH = 160, 100, 12, 0.003
CROP = [0, 0, W, 90]


def clip(folder: Path, grey: int) -> Path:
    """A thousand pictures a second. Each is a little brighter than the last one, and its lowest rows are white, as burnt-in writing is."""
    pictures = np.full((N, H, W, 3), grey, np.uint8) + (4 * np.arange(N, dtype=np.uint8))[:, None, None, None]
    pictures[:, 92:] = 255
    folder.mkdir()
    media.write_video(folder / "real.mp4", pictures, 30)
    return Clip(folder / "real.mp4", (W, H), np.arange(N) / 1000).save(folder / "clip")


def frames(folder: Path, grey: int) -> Path:
    (folder / "images").mkdir(parents=True)
    for k in range(N):
        media.write_image(folder / "images" / f"{k:06d}.png", np.full((H, W, 3), grey, np.uint8))
    return Frames(folder / "images", (W, H), np.arange(N) / 1000, "full", renderer="test@1").save(folder / "frames")


def crash(folder: Path, engine: str) -> tuple[Path, Path]:
    known = Quantity(15.0, "m/s", 0.1, 0, 40, "measured", "a test")
    wall = Obstacle("wall", np.eye(4).tolist(), [0.5, 2.0, 1.4], 0.6)
    touch = Quantity(TOUCH, "s", 0.001, 0, 1, "measured", "a test")
    impact = Impact(known, np.eye(4), wall, end_s=0.1, touch_s=touch)
    course = Course(
        t=np.array([-0.01, 0.0, 0.1]), x0=np.zeros((3, 3), np.float32), move=np.zeros((3, 3, 3), np.int16),
        strain=np.zeros((1, 1), np.uint8), t_strain=np.array([0.0]), gone=np.array([np.inf], np.float32), engine=engine,
    )  # fmt: skip
    return impact.save(folder / "impact"), course.save(folder / "course")


@pytest.fixture
def given(tmp_path: Path) -> dict[str, Path]:
    impact, course = crash(tmp_path, "courant@1")
    return {
        "impact": impact, "course": course,
        "right": clip(tmp_path / "a", 20), "right_drawn": frames(tmp_path / "b", 130),
        "below": clip(tmp_path / "c", 60), "below_drawn": frames(tmp_path / "d", 170), "steel": frames(tmp_path / "e", 210),
    }  # fmt: skip


@pytest.fixture
def pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The pages of the film before anything is encoded, which takes a minute."""
    shot: list[np.ndarray] = []

    def write(path: Path, pictures, fps: float, crf: int) -> None:
        shot[:] = [picture[::4, ::4].copy() for picture in pictures]
        path.write_bytes(b"")

    def film(given: dict[str, Path], name: str = "out") -> np.ndarray:
        want = {"crops": {"right": CROP, "below": CROP}, "event": [1, 9], "sheet": [2, 5], "credit": "Whose film"}
        with monkeypatch.context() as patch:
            patch.setattr(media, "write_video", write)
            call(views, given, tmp_path / name, want)
        return np.stack(shot)

    return film


HEAD, END, HALF = (
    shown.HEAD // 4,
    (shown.HEAD + shown.HIGH) // 4,
    shown.page.WIDTH // 8,
)  # on a page that is four times smaller


def test_every_picture_of_the_event_stays_as_long_as_the_others(given: dict[str, Path], pages) -> None:
    """Fifty times slower, so three pages each at sixty a second; the first and the last one are held."""
    film = pages({k: given[k] for k in ("impact", "course", "right", "right_drawn")})
    left = film[:, (HEAD + END) // 2, HALF // 2, 1].astype(int)
    slow = left[shown.pages_in_real_time(N / 1000) :]
    steps = np.flatnonzero(np.abs(np.diff(slow)) > 2)
    assert np.diff(steps)[:7].tolist() == [3] * 7


def test_nothing_of_what_is_written_into_the_film_is_seen(given: dict[str, Path], pages) -> None:
    """It is white, and the only white in the pictures is the line across them."""
    white = (pages(given)[:, HEAD:END] > 235).all(-1)
    assert white.any() and white.sum(2).max() <= 1


def test_what_no_engine_computed_is_not_called_a_simulation(given: dict[str, Path], tmp_path: Path, pages) -> None:
    impact, course = crash(tmp_path / "x", "mock@1")
    computed, made_up = (
        pages(some)[0, :HEAD].astype(int) for some in (given, given | {"impact": impact, "course": course})
    )
    assert (computed[:, :HALF] == made_up[:, :HALF]).all() and np.abs(
        computed[:, HALF:] - made_up[:, HALF:]
    ).max() > 100


def test_there_is_a_part_for_each_camera_that_is_there(given: dict[str, Path], pages) -> None:
    alone = {k: given[k] for k in ("impact", "course", "right", "right_drawn")}
    both = alone | {k: given[k] for k in ("below", "below_drawn")}
    lengths = [len(pages(some)) for some in (alone, both, given)]
    assert lengths[0] < lengths[1] < lengths[2]


def test_what_has_to_be_known_of_the_drawing_is_said_at_the_end(given: dict[str, Path], tmp_path: Path, pages) -> None:
    alone = {k: given[k] for k in ("impact", "course", "right", "right_drawn")}
    drawn = Frames.load(given["right_drawn"])
    drawn.about = ["Computed long before."]
    told = pages(alone | {"right_drawn": drawn.save(tmp_path / "known")})
    assert (
        (told[-1] == told[-shown.page.WIDTH // 8]).all()
        and (told[-1, HEAD:END] > 150).any()
        and told[-1, :HEAD].max() < 40
    )


def test_a_sheet_for_each_camera(given: dict[str, Path], tmp_path: Path, pages) -> None:
    pages(given)
    for name in ("right", "below"):
        assert media.read_image(tmp_path / "out" / "report" / f"{name}.png").ndim == 3


def test_a_pair_needs_both_its_sides(given: dict[str, Path], pages) -> None:
    del given["below_drawn"]
    with pytest.raises(Refused, match="half_a_pair"):
        pages(given)


def test_nobody_guesses_when_the_first_touch_was(given: dict[str, Path], tmp_path: Path, pages) -> None:
    impact = replace(Impact.load(given["impact"]), touch_s=None).save(tmp_path / "untimed")
    with pytest.raises(Refused, match="no_clock"):
        pages(given | {"impact": impact})
