"""Pairs of another project beside ours at their size and compression."""

import json
from pathlib import Path

import numpy as np
import pytest
from two_takes import PARAMS, H, W

from real2sim.contract import Clip, Frames, Report, call, media
from real2sim.judge.modules import sheets
from real2sim.judge.parent import gather
from real2sim.judge.picture import BAR, fill, sheet
from real2sim.judge.protocol import Pair

BOX, MOMENTS = [8, 4, 96, 64], [1, 5, 9, 17]


@pytest.fixture(scope="module")
def parent(takes: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ten pairs as they are cut from a page: take 1 as their recording, its colours turned as their simulation."""
    folder = tmp_path_factory.mktemp("parent")
    for n in range(10):
        place = folder / "pairs" / f"{n:02d}-scene"
        place.mkdir(parents=True)
        Clip.load(takes["clip"]).save(place / "clip")
        Frames.load(takes["other"]).save(place / "frames")
        source = {"bits_per_pixel": 0.5 if n else 0.05, "key_frame_every": 250, "codec": "h264"}
        about = {"scene": f"scene {n // 2}", "box": BOX, "moments": MOMENTS, "source": source}
        (place / "pair.json").write_text(json.dumps(about))
    return gather(folder / "pairs", folder / "pictures").save(folder / "artifact")


@pytest.fixture(scope="module")
def made(takes: dict[str, Path], parent: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Report, list[Pair]]:
    out = tmp_path_factory.mktemp("sheets")
    inputs = {name: takes[name] for name in ("clip", "masks", "clip2", "masks2")}
    call(sheets, inputs | {"frames": takes["other"], "parent": parent}, out, PARAMS, 5)
    return Report.load(out / "sheets"), [Pair(**json.loads(line)) for line in Report.load(out / "key").notes]


def halves(report: Report, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """(the simulated side, the real one)."""
    seen = media.read_image(report.compare / f"{pair.judge:02d}" / f"{pair.name}.png")
    half = (seen.shape[1] - BAR) // 2
    left, right = seen[:, :half], seen[:, -half:]
    return (left, right) if pair.side == "left" else (right, left)


def test_the_parents_pictures_arrive_as_they_are(takes: dict[str, Path], made: tuple[Report, list[Pair]]) -> None:
    report, pairs = made
    assert report.metrics == {"test": 20, "sight": 20, "real": 10, "parent": 10, "matched": 10, "missing": 0}
    (x, y, width, height), clip = BOX, Clip.load(takes["clip"]).read()
    clean = sheet([clip[f, y : y + height, x : x + width] for f in MOMENTS])
    for pair in (pair for pair in pairs if pair.kind == "parent"):
        simulated, real = halves(report, pair)
        assert np.array_equal(real, clean) and np.array_equal(simulated, clean[..., ::-1])


def test_ours_are_as_large_and_as_coarse_as_the_parents(
    takes: dict[str, Path], made: tuple[Report, list[Pair]]
) -> None:
    report, pairs = made
    error = {}
    for pair in (pair for pair in pairs if pair.kind == "matched"):
        simulated, real = halves(report, pair)
        assert real.shape == simulated.shape == (2 * BOX[3], 2 * BOX[2], 3)
        assert real[..., 0].mean() > real[..., 2].mean() + 20  # the block and the table are red, turned they are blue
        assert simulated[..., 2].mean() > simulated[..., 0].mean() + 20
        error[pair.crop] = grain(real)
    assert error["00-scene"] < 0.6 * min(value for name, value in error.items() if name != "00-scene")


def grain(picture: np.ndarray) -> float:
    """What the encoder takes first: the noise on the bare table in the top right corner of the first picture."""
    return float(picture[2:12, -40:-4].std((0, 1)).mean())


def test_fill_keeps_the_middle_and_leaves_no_border() -> None:
    frame = np.zeros((H, W, 3), np.uint8)
    frame[40:56, 100:116] = 255
    for size in ((W, H), (80, 80), (120, 48), (60, 36)):
        seen = fill(frame, size, (108, 48))
        assert seen.shape == (size[1], size[0], 3)
        rows, columns = np.nonzero(seen[..., 0] > 128)
        scale = max(size[0] / W, size[1] / H)
        assert (np.ptp(rows) + 1, np.ptp(columns) + 1) == pytest.approx((16 * scale, 16 * scale), abs=1.1)


def test_the_gathered_artifact_says_how_each_was_compressed(parent: Path) -> None:
    report = Report.load(parent)
    assert report.metrics == {"pairs": 10, "scenes": 5}
    first = json.loads(report.notes[0])
    assert first == {
        "name": "00-scene",
        "scene": "scene 0",
        "size": BOX[2:],
        "bits_per_pixel": 0.05,
        "key_frame_every": 250,
    }
