"""A render that passes for a video: same clock, same size, and the pictures that were drawn."""

from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Clip, Frames, Refused, call, media
from real2sim.evaluate.modules import film

W, H, N, FPS, FIRST = 160, 96, 12, 30.0, 3


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Grey, held out, and it begins at the fourth picture of its file."""
    folder = tmp_path_factory.mktemp("clip")
    media.write_video(folder / "real.mp4", np.full((N + FIRST, H, W, 3), 90, np.uint8), FPS)
    t = np.arange(N) / FPS
    return Clip(folder / "real.mp4", (W, H), t, FIRST, "left", True, 0.012, 0.03, holdout=True).save(folder / "clip")


def drawn(folder: Path, first: int, count: int) -> tuple[Path, np.ndarray]:
    """Frames that get brighter from left to right and from one to the next."""
    pictures = np.zeros((count, H, W, 3), np.uint8)
    pictures += (np.linspace(20, 120, W)[None, None, :, None] + 8 * np.arange(count)[:, None, None, None]).astype(
        np.uint8
    )
    (folder / "images").mkdir(parents=True)
    for k, picture in enumerate(pictures):
        media.write_image(folder / "images" / f"{k:06d}.png", picture)
    t = (first + np.arange(count)) / FPS
    return Frames(folder / "images", (W, H), t, renderer="test@1").save(folder / "frames"), pictures


def test_a_render_becomes_a_clip_like_the_real_one(clip: Path, tmp_path: Path) -> None:
    frames, pictures = drawn(tmp_path, 0, N)
    made = Clip.load(call(film, {"clip": clip, "frames": frames}, tmp_path / "out").outputs["clip"])
    real = Clip.load(clip)
    for name in ("size", "view", "static_camera", "exposure_s", "readout_s", "holdout"):
        assert getattr(made, name) == getattr(real, name), name
    assert np.array_equal(made.t, real.t)
    assert np.abs(made.read().astype(int) - pictures).max() <= 3
    assert made.source["drawn_by"] == "test@1"


def test_a_part_of_the_clip_is_refused(clip: Path, tmp_path: Path) -> None:
    frames, _ = drawn(tmp_path, 4, 5)
    with pytest.raises(Refused, match="part_of_clip"):
        call(film, {"clip": clip, "frames": frames}, tmp_path / "out")
