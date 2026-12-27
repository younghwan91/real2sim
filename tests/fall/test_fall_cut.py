"""Nothing that happens after the cut may reach anybody, whatever is asked for."""

import numpy as np
import pytest

from real2sim.contract import Clip, Refused, call, media
from real2sim.fall import modules
from real2sim.fall.cut import cut

LAST = 5


@pytest.fixture(scope="module")
def two_films(tmp_path_factory):
    """The same six pictures, then two different events."""
    folder, rng = tmp_path_factory.mktemp("films"), np.random.default_rng(0)
    before = rng.integers(0, 255, (LAST + 1, 9, 16, 3), np.uint8)
    paths = []
    for name in ("one", "other"):
        after = rng.integers(0, 255, (12, 9, 16, 3), np.uint8)
        frames = np.concatenate([before, after]).repeat(16, 1).repeat(16, 2)
        paths.append(folder / f"{name}.mp4")
        media.write_video(paths[-1], frames, 30, crf=0)
    return paths


def test_the_copy_is_exact_and_ends_there(two_films, tmp_path):
    copy = cut(two_films[0], LAST, tmp_path / "copy.mp4")
    assert media.probe(copy)["n_frames"] == LAST + 1
    np.testing.assert_array_equal(media.read_video(copy), media.read_video(two_films[0], stop=LAST + 1))
    np.testing.assert_allclose(media.probe(copy)["times"], np.arange(LAST + 1) / 30, atol=1e-3)


def test_what_happens_later_changes_no_byte(two_films, tmp_path):
    first, second = (cut(film, LAST, tmp_path / film.name).read_bytes() for film in two_films)
    assert first == second


def test_a_later_frame_cannot_be_asked_for(two_films, tmp_path):
    copy = cut(two_films[0], LAST, tmp_path / "copy.mp4")
    assert len(media.read_video(copy, start=3)) == 3
    assert len(media.read_video(copy, start=3, stop=99)) == 3
    with pytest.raises(ValueError, match="no frames"):
        media.read_video(copy, start=LAST + 1)


def test_too_few_frames_leave_nothing(two_films, tmp_path):
    with pytest.raises(ValueError, match="18 frames came out"):
        cut(two_films[0], 18, tmp_path / "copy.mp4")
    assert not list(tmp_path.iterdir())


def test_the_module_hands_on_the_copy_only(two_films, tmp_path):
    Clip(video=two_films[0], size=(256, 144), t=np.arange(18) / 30, source={"sha256": "x"}).save(tmp_path / "in")
    call(modules.cut, {"clip": tmp_path / "in"}, tmp_path / "out", {"last": LAST})
    got = Clip.load(tmp_path / "out" / "clip")
    assert (len(got), got.source) == (LAST + 1, {"sha256": "x", "cut_after_frame": LAST})
    assert media.probe(got.video)["n_frames"] == LAST + 1
    np.testing.assert_array_equal(got.read(0, 99), media.read_video(two_films[1], stop=LAST + 1))


@pytest.mark.parametrize("last", [None, 0, "5", 5.0])
def test_the_frame_has_to_be_named(two_films, tmp_path, last):
    Clip(video=two_films[0], size=(256, 144), t=np.arange(18) / 30).save(tmp_path / "in")
    with pytest.raises(ValueError, match="name the last frame"):
        call(modules.cut, {"clip": tmp_path / "in"}, tmp_path / "out", {"last": last})


def test_a_clip_that_ends_before_is_refused(two_films, tmp_path):
    Clip(video=two_films[0], size=(256, 144), t=np.arange(18) / 30).save(tmp_path / "in")
    with pytest.raises(Refused, match="clip_too_short"):
        call(modules.cut, {"clip": tmp_path / "in"}, tmp_path / "out", {"last": 18})
