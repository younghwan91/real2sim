import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from two_takes import CROPS

from real2sim.contract import Report, call, media
from real2sim.judge import viewer
from real2sim.judge.modules import viewer_video
from real2sim.judge.protocol import Pair, seal

VIEWS = {**CROPS, "more": [10, 10], "again": [60, 40], "last": [70, 10], "between": [20, 24], "under": [50, 40]}
DAMAGED = {"smoothed": "between", "saturated": "under"}


def test_ten_pairs_eight_of_them_simulated() -> None:
    for rendered in ([1], [1, 2]):
        for seed in range(30):
            pairs = viewer.plan(rendered, viewer.VIEWS, viewer.DAMAGED, seed)
            assert [pair.name for pair in pairs] == [str(n) for n in range(1, 11)]
            assert Counter(pair.kind for pair in pairs) == {"test": 8, "sight": 2}
            shown = [(pair.take, pair.crop) for pair in pairs if pair.kind == "test"]
            assert len(set(shown)) == 8 and {take for take, _ in shown} == set(rendered)
            # No recording comes back beside its damaged copy, and a take that was not rendered is not shown at all.
            assert len({(pair.take, pair.crop) for pair in pairs}) == 10
            assert {pair.take for pair in pairs} == set(rendered)
    left = [pair.side == "left" for seed in range(300) for pair in viewer.plan([1], viewer.VIEWS, viewer.DAMAGED, seed)]
    assert abs(np.mean(left) - 0.5) < 0.03


def test_the_video_shows_what_the_key_says(
    takes: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(viewer, "CANVAS", (480, 270))
    inputs = {"clip": takes["clip"], "masks": takes["masks"], "frames": takes["other"]}
    call(viewer_video, inputs, tmp_path, {"first": 8, "last": 12, "views": VIEWS, "damaged": DAMAGED}, seed=4)
    video, key = (Report.load(tmp_path / name) for name in ("video", "key"))
    assert video.notes == [f"key sha256 {seal(key.notes)}"]
    seen = media.read_video(video.compare).astype(int)
    each = 3 * 5 + 60 + 120  # three times five pictures, 2 s of the last one, 4 s of grey
    assert len(seen) == 10 * each
    for n, pair in enumerate(Pair(**json.loads(line)) for line in key.notes):
        moving, grey = seen[n * each : (n + 1) * each - 120], seen[(n + 1) * each - 60]
        assert np.abs(moving[5] - moving[0]).mean() < 1 and np.abs(moving[-1] - moving[14]).mean() < 1
        assert np.ptp(grey[: 270 // 3]) < 12
        half = {"left": np.s_[100:240, 20:220], "right": np.s_[100:240, 260:460]}
        warmth = {side: (moving[2][at][..., 0] - moving[2][at][..., 2]).mean() for side, at in half.items()}
        other = "right" if pair.side == "left" else "left"
        if pair.kind == "test":  # the stand-in for the simulation has red and blue exchanged
            assert warmth[pair.side] < 0 < warmth[other]
        else:
            assert warmth[pair.side] > 0 and warmth[other] > 0


def test_both_sides_reach_the_encoder_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    for canvas in ((480, 270), (1920, 1080)):
        monkeypatch.setattr(viewer, "CANVAS", canvas)
        frame = np.random.default_rng(0).integers(0, 255, (96, 160, 3), np.uint8)
        side = viewer.pane(frame, [])
        picture = viewer._canvas(3, side, side)
        middle = canvas[0] // 2
        rows = np.arange(canvas[1]) > 0.36 * canvas[1]  # below the letters L and R
        left, right = picture[rows][:, :middle], picture[rows][:, middle:]
        x = [np.flatnonzero((half != viewer.GREY).any((0, 2)))[0] for half in (left, right)]
        assert x[0] == x[1] and x[0] % 2 == 0 and np.array_equal(left, right)


def test_the_viewers_letters_are_read_by_the_rule() -> None:
    pairs = viewer.plan([1], viewer.VIEWS, viewer.DAMAGED, 1)
    right = ["LR"[pair.side == "right"] for pair in pairs]
    tests = [n for n, pair in enumerate(pairs) if pair.kind == "test"]
    sights = [n for n, pair in enumerate(pairs) if pair.kind == "sight"]

    def wrong(places: list[int]) -> str:
        return "".join("LR"[letter == "L"] if n in places else letter for n, letter in enumerate(right))

    assert "can tell" in viewer.verdict(pairs, wrong([])) and "8 of 8" in viewer.verdict(pairs, wrong([]))
    assert "7 of 8: the viewer can tell" in viewer.verdict(pairs, wrong(tests[:1]))
    assert "not a pass" in viewer.verdict(pairs, wrong(tests[:2]))
    assert "was missed" in viewer.verdict(pairs, wrong(sights[:1]))
    with pytest.raises(ValueError, match="10 letters"):
        viewer.verdict(pairs, "LRL")
