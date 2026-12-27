from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Clip, Frames, Refused, Report, call, media
from real2sim.evaluate.modules import compare

W, H, N, FPS = 320, 180, 24, 30.0


def scene(shift: int = 0) -> np.ndarray:
    """Coloured noise that stands still, and a bar that moves by 4 px per frame."""
    rng = np.random.default_rng(3)
    still = np.kron(rng.integers(90, 150, (H // 4, W // 4, 3)), np.ones((4, 4, 1))).astype(np.uint8)
    frames = np.repeat(still[None], N, 0)
    for f in range(N):
        frames[f, 60:120, 20 + shift + 4 * f : 40 + shift + 4 * f] = (220, 40, 30)
    return frames


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("clip")
    media.write_video(folder / "real.mp4", scene(), FPS, crf=1)
    return Clip(folder / "real.mp4", (W, H), np.arange(N) / FPS).save(folder / "clip")


def rendered(folder: Path, pictures: np.ndarray, first: int = 0) -> Path:
    (folder / "images").mkdir(parents=True)
    for i, picture in enumerate(pictures):
        media.write_image(folder / "images" / f"{i:06d}.png", picture)
    t = (first + np.arange(len(pictures))) / FPS
    return Frames(folder / "images", (pictures.shape[2], pictures.shape[1]), t, renderer="test@1").save(
        folder / "frames"
    )


def test_the_two_panes_are_treated_alike(clip: Path, tmp_path: Path) -> None:
    same = rendered(tmp_path, Clip.load(clip).read())
    call(compare, {"clip": clip, "frames": same}, tmp_path / "out")
    report = Report.load(tmp_path / "out" / "report")
    seen = media.read_video(report.compare).astype(float)
    left, right = seen[:, :, :W], seen[:, :, W:]
    assert seen.shape == (N, H, 2 * W, 3) and report.metrics["frames"] == N
    truth = Clip.load(clip).read().astype(float)
    damage = [np.abs(pane - truth).mean() for pane in (left, right)]
    assert max(damage) < 3 and damage[0] == pytest.approx(damage[1], rel=0.02)


def test_swap_changes_the_sides_and_nothing_else(clip: Path, tmp_path: Path) -> None:
    other = rendered(tmp_path, np.full_like(scene(), 128))
    panes = {}
    for swap in (False, True):
        call(compare, {"clip": clip, "frames": other}, tmp_path / str(swap), {"swap": swap})
        seen = media.read_video(Report.load(tmp_path / str(swap) / "report").compare)
        panes[swap] = [float(seen[:, :, :W].std()), float(seen[:, :, W:].std())]
    assert panes[False][0] > 15 and panes[False][1] < 1
    assert panes[True][1] > 15 and panes[True][0] < 1


def test_a_render_of_some_frames_is_laid_beside_the_same_moments(clip: Path, tmp_path: Path) -> None:
    part = rendered(tmp_path, scene()[10:16], first=10)
    call(compare, {"clip": clip, "frames": part}, tmp_path / "out")
    seen = media.read_video(Report.load(tmp_path / "out" / "report").compare).astype(int)
    red = [np.nonzero(f[90, :, 0] - f[90, :, 1] > 120)[0] for f in seen]
    assert len(seen) == 6
    for f, x in enumerate(red):
        left = 20 + 4 * (10 + f)
        assert x.min() == pytest.approx(left, abs=2) and x.max() == pytest.approx(W + left + 19, abs=2)


def test_the_number_is_drawn_only_when_asked(clip: Path, tmp_path: Path) -> None:
    same = rendered(tmp_path, scene())
    corners = {}
    for debug in (False, True):
        call(compare, {"clip": clip, "frames": same}, tmp_path / str(debug), {"debug": debug})
        seen = media.read_video(Report.load(tmp_path / str(debug) / "report").compare)
        corners[debug] = [seen[-1, 8:40, x : x + 60].astype(int) for x in (8, W + 8)]
    assert all((np.abs(a - b) > 60).mean() > 0.05 for a, b in zip(corners[False], corners[True]))


def test_the_sheet_shows_the_asked_frames_real_above_simulated(clip: Path, tmp_path: Path) -> None:
    grey = rendered(tmp_path, np.full_like(scene()[5:15], 128), first=5)
    params = {"sheet": [5, 7, 9, 11, 14]}
    folder = call(compare, {"clip": clip, "frames": grey}, tmp_path / "out", params).outputs["report"]
    seen = media.read_image(folder / "sheet.png").astype(int)
    height = 480 * H // W
    assert seen.shape == (4 * height, 4 * 480, 3)
    assert (seen[height + 60 : 2 * height] == 128).all()  # below the frame numbers of the simulated row
    middle = seen[height // 2]
    red = np.flatnonzero(middle[:, 0] - middle[:, 1] > 120)
    starts = red[np.diff(red, prepend=-9) > 1] - 480 * np.arange(4)
    assert starts == pytest.approx([1.5 * (20 + 4 * f) for f in (5, 7, 9, 11)], abs=2)
    assert not seen[2 * height :, 480:].any()  # the second row holds one pair
    for number in (4, 15):
        with pytest.raises(Refused, match="bad_frame"):
            call(compare, {"clip": clip, "frames": grey}, tmp_path / "out", {"sheet": [number]})


def test_other_grids_and_clocks_are_refused(clip: Path, tmp_path: Path) -> None:
    small = rendered(tmp_path / "small", scene()[:, ::2, ::2])
    with pytest.raises(Refused, match="other_grid"):
        call(compare, {"clip": clip, "frames": small}, tmp_path / "out")
    late = rendered(tmp_path / "late", scene(), first=N)
    with pytest.raises(Refused, match="other_clock"):
        call(compare, {"clip": clip, "frames": late}, tmp_path / "out")
