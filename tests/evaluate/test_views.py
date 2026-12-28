"""The film for people of a crash: every camera's pair on one clock, which starts at the first touch."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Clip, Course, Frames, Impact, Obstacle, Quantity, Refused, call, media
from real2sim.crash.modules import MADE_UP
from real2sim.evaluate import video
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


def frames(folder: Path, grey: int, count: int = N) -> Path:
    (folder / "images").mkdir(parents=True)
    for k in range(count):
        media.write_image(folder / "images" / f"{k:06d}.png", np.full((H, W, 3), grey, np.uint8))
    return Frames(folder / "images", (W, H), np.arange(count) / 1000, "full", renderer="test@1").save(folder / "frames")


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

    def film(
        given: dict[str, Path], crop: list[int] = CROP, clear: list[int] = CROP, sheet: tuple[int, ...] = (2, 5)
    ) -> np.ndarray:
        want = {"crops": {"right": crop, "below": crop}, "clear": {"right": clear}, "event": [1, 9], "sheet": list(sheet),
                "credit": "Whose film"}  # fmt: skip
        with monkeypatch.context() as patch:
            patch.setattr(media, "write_video", write)
            call(views, given, tmp_path / "out", want)
        return np.stack(shot)

    return film


# On a page that is four times smaller
HEAD, END, HALF = shown.HEAD // 4, (shown.HEAD + shown.HIGH) // 4, shown.page.WIDTH // 8
# Pages of the first part: nine pictures slowly, two that go on faster; and of the second one
FIRST = round((0.009 * shown.SLOW + 0.002 * shown.ON + shown.FIRST + shown.LAST) * shown.RATE)
LINE = round((0.009 * shown.BRISK + shown.FIRST + shown.LAST) * shown.RATE)


def test_every_picture_of_the_event_stays_as_long_as_the_others(given: dict[str, Path], pages) -> None:
    """The film begins with it, fifty times slower: three pages each at sixty a second, the first one held. What comes after it is over at
    once, and the last picture is held."""
    film = pages({k: given[k] for k in ("impact", "course", "right", "right_drawn")})
    left = film[:FIRST, (HEAD + END) // 2, HALF // 2, 1].astype(int)
    steps = np.flatnonzero(np.abs(np.diff(left)) > 2)
    assert steps[0] == round(shown.FIRST * shown.RATE) + 2 and np.diff(steps).tolist() == [3] * 8 + [1]
    assert FIRST - steps[-1] - 1 >= round(shown.LAST * shown.RATE)


def test_a_wide_pair_lies_above_each_other_and_is_as_high_as_the_page(given: dict[str, Path], pages) -> None:
    """That shows it larger than side by side. All words stand beside it."""
    first = pages(given, crop=[0, 0, W, 60])[0].astype(int)
    real, drawn = np.split(first, 2)
    ends = first.shape[1] - round(len(real) * W / 60) + 4
    assert np.abs(real[2:-2, ends:, 1] - 24).max() < 8 and np.abs(drawn[2:-2, ends:] - 130).max() < 8
    ink = [(rows[:, : ends - 8] > 130).any() for rows in np.split(first, 6)]
    assert ink == [True] * 6  # what is seen, a title, the time, the other title, whose film it is


def test_the_line_comes_right_after_the_first_pair_in_a_picture_that_fills_its_pane(
    given: dict[str, Path], pages
) -> None:
    """The pair shows only the car; alone there is room for the hall above and below it, but not for what is written into the film."""
    film = pages(given, crop=[0, 30, W, 50], clear=[0, 0, W, 90]).astype(int)
    white = (film > 235).all(-1)
    line = white[:, HEAD + 1 : END - 1].all(1).any(1)  # it is 3 px wide, and only every fourth pixel is looked at
    assert line[FIRST : FIRST + LINE].mean() > 0.6 and not line[:FIRST].any()
    assert white[line][:, HEAD:END].sum((1, 2)).max() <= END - HEAD
    assert film[FIRST + 5, HEAD + 1 : END - 1].min() > shown.page.DARK + 4


def test_the_other_camera_is_seen_small_beside_the_first(given: dict[str, Path], tmp_path: Path, pages) -> None:
    """Real below the title of the real one, computed below that of the computed one, and never a picture that is long over."""
    given |= {"below_drawn": frames(tmp_path / "few", 170, 4)}
    film = pages(given, crop=[0, 0, W, 60])[:FIRST].astype(int)
    column = film[:, :, 12 : 420 // 4 - 12, 1]
    seen = lambda page, half, grey: (np.abs(np.split(page, 2)[half] - grey) < 9).mean()
    assert seen(column[0], 0, 62) > 0.2 and seen(column[0], 1, 170) > 0.2
    assert seen(column[-1], 1, 170) < 0.01 and seen(column[-1], 0, 72) < 0.01


def test_nothing_of_what_is_written_into_the_film_is_seen(given: dict[str, Path], pages) -> None:
    """It is white, and the only white in the pictures is the line across them."""
    white = (pages(given)[:, HEAD:END] > 235).all(-1)
    assert white.any() and white.sum(2).max() <= 1


def test_what_no_engine_computed_is_called_that(given: dict[str, Path], tmp_path: Path, pages) -> None:
    """Whether the course says so or the drawing that was made of it."""
    impact, course = crash(tmp_path / "x", "mock@1")
    drawing = Frames.load(given["right_drawn"])
    drawing.about = [MADE_UP]
    drawing = drawing.save(tmp_path / "drawing")
    cases = given, given | {"impact": impact, "course": course}, given | {"right_drawn": drawing}
    computed, made_up, drawn = (pages(some)[0, :HEAD].astype(int) for some in cases)
    assert (made_up == drawn).all() and (computed[:, :HALF] == made_up[:, :HALF]).all()
    assert np.abs(computed - made_up).max() > 100


def test_a_film_that_was_drawn_is_never_called_real(given: dict[str, Path], tmp_path: Path, pages) -> None:
    """The synthetic truth goes through the same steps as the recording of a test."""
    recording = Clip.load(given["right"])
    drawn = replace(recording, source={"drawn_by": "crash.filmed"}).save(tmp_path / "drawn")
    for page in (0, FIRST + 5):
        real, other = (pages(some)[page, :HEAD].astype(int) for some in (given, given | {"right": drawn}))
        assert np.abs(real - other)[:, :HALF].max() > 100
    assert "real" not in shown.DRAWN.lower().replace("not a real one", "")


def test_there_is_a_part_for_each_camera_that_is_there(given: dict[str, Path], pages) -> None:
    alone = {k: given[k] for k in ("impact", "course", "right", "right_drawn")}
    both = alone | {k: given[k] for k in ("below", "below_drawn")}
    lengths = [len(pages(some)) for some in (alone, both, given)]
    assert lengths[0] < lengths[1] < lengths[2]


def test_what_has_to_be_known_of_the_drawing_is_said_at_the_end(given: dict[str, Path], tmp_path: Path, pages) -> None:
    alone = {k: given[k] for k in ("impact", "course", "right", "right_drawn")}
    drawn = Frames.load(given["right_drawn"])
    drawn.about = ["Computed long before.", "Whoever reads this needs as long again."]
    told = pages(alone | {"right_drawn": drawn.save(tmp_path / "known")})
    last = told[-round(2 * shown.READING * shown.RATE) :]
    assert (last == last[-1]).all() and (last[-1, HEAD:END] > 150).any() and last[-1, :HEAD].max() < 40


def test_a_sheet_for_each_camera(given: dict[str, Path], tmp_path: Path, pages) -> None:
    """A course may end before the film does, and the pictures after its end are left out."""
    pages(given, sheet=(2, 5, N + 200))
    for name in ("right", "below"):
        assert media.read_image(tmp_path / "out" / "report" / f"{name}.png").shape[1] == 2 * video.COLUMN


def test_a_pair_needs_both_its_sides(given: dict[str, Path], pages) -> None:
    del given["below_drawn"]
    with pytest.raises(Refused, match="half_a_pair"):
        pages(given)


def test_nobody_guesses_when_the_first_touch_was(given: dict[str, Path], tmp_path: Path, pages) -> None:
    impact = replace(Impact.load(given["impact"]), touch_s=None).save(tmp_path / "untimed")
    with pytest.raises(Refused, match="no_clock"):
        pages(given | {"impact": impact})
