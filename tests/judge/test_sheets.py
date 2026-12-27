import json
from pathlib import Path

import numpy as np
import pytest
from two_takes import CROPS, PARAMS, WINDOWS

from real2sim.contract import Clip, Masks, Refused, Report, call, media
from real2sim.judge import answers, draw
from real2sim.judge.modules import sheets
from real2sim.judge.picture import BAR, cut, sheet
from real2sim.judge.protocol import Pair, seal
from real2sim.judge.takes import Take


def make(
    takes: dict[str, Path], out: Path, seed: int = 5, swapped: bool = False, **more: Path
) -> tuple[Report, Report, list[Pair]]:
    inputs = {name: takes[name] for name in ("clip", "masks", "clip2", "masks2")}
    call(sheets, inputs | more, out, PARAMS | {"swapped": swapped}, seed)
    made, key = (Report.load(out / name) for name in ("sheets", "key"))
    return made, key, [Pair(**json.loads(line)) for line in key.notes]


def halves(made: Report, pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """(the side that the key names, the other one)."""
    seen = media.read_image(made.compare / f"{pair.judge:02d}" / f"{pair.name}.png")
    half = (seen.shape[1] - BAR) // 2
    left, right = seen[:, :half], seen[:, -half:]
    return (left, right) if pair.side == "left" else (right, left)


def real(takes: dict[str, Path], name: str, pair: Pair) -> np.ndarray:
    clip = Clip.load(takes[name]).read()
    return sheet([cut(clip[f], CROPS[pair.crop]) for f in WINDOWS[pair.window]])


def test_real_frames_sent_through_as_a_render_come_out_bit_identical(takes: dict[str, Path], tmp_path: Path) -> None:
    made, _, pairs = make(takes, tmp_path, frames=takes["same"])
    tests = [pair for pair in pairs if pair.kind == "test"]
    assert len(tests) == 20
    for pair in tests:
        named, other = halves(made, pair)
        assert np.array_equal(named, other) and np.array_equal(named, real(takes, "clip", pair))


def test_the_key_says_where_everything_stands(takes: dict[str, Path], tmp_path: Path) -> None:
    made, key, pairs = make(takes, tmp_path, frames=takes["other"])
    assert made.metrics == key.metrics | {"missing": 0} == {"test": 20, "sight": 20, "real": 10, "missing": 0}
    for pair in pairs:
        named, other = halves(made, pair)
        clean = real(takes, "clip2" if pair.take == 2 else "clip", pair)
        assert np.array_equal(other, clean)
        if pair.kind == "test":
            assert np.array_equal(named, clean[..., ::-1])
        elif pair.kind == "real":
            assert np.array_equal(named, real(takes, "clip2", pair))
        else:
            assert not np.array_equal(named, clean)


def test_the_pictures_give_nothing_away(takes: dict[str, Path], tmp_path: Path) -> None:
    made, key, pairs = make(takes, tmp_path, frames=takes["other"])
    files = sorted(made.compare.rglob("*.png"))
    assert len(files) == len(pairs) and {file.stem for file in files} == {pair.name for pair in pairs}
    assert not any(file.read_bytes().count(b"tEXt") for file in files)
    assert made.notes[0] == f"key sha256 {seal(key.notes)}" and json.loads(made.notes[1])["windows"] == WINDOWS


def test_the_seed_decides_and_without_a_render_it_is_a_rehearsal(takes: dict[str, Path], tmp_path: Path) -> None:
    dealt = [make(takes, tmp_path / str(i), seed)[1].notes for i, seed in enumerate((5, 5, 6))]
    assert dealt[0] == dealt[1] != dealt[2]
    assert {json.loads(line)["kind"] for line in dealt[0]} == {"sight", "real"}


def test_a_held_out_take_is_drawn_by_deal_exactly_as_the_module_draws_it(
    takes: dict[str, Path], tmp_path: Path
) -> None:
    whole, key, pairs = make(takes, tmp_path / "whole", frames=takes["other"])
    inputs = {"clip": takes["clip"], "masks": takes["masks"], "frames": takes["other"]}
    call(sheets, inputs, tmp_path / "half", PARAMS, 5)
    half, same_key = (Report.load(tmp_path / "half" / name) for name in ("sheets", "key"))
    assert same_key.notes == key.notes and half.metrics["missing"] == 20
    shown = [pair for pair in pairs if draw.file(half.compare, pair).exists()]
    assert not any(pair.kind == "real" or pair.take == 2 for pair in shown) and len(shown) == 30

    folder, moments = tmp_path / "x", [f for window in WINDOWS.values() for f in window]
    with pytest.raises(ValueError, match="20 pairs show a take that is held out"):
        answers.deal(half, key, folder, {})
    assert not folder.exists()
    given = {n: (Clip.load(takes[f"clip{end}"]), Masks.load(takes[f"masks{end}"])) for n, end in ((1, ""), (2, "2"))}
    prompts = answers.deal(half, key, folder, {n: Take.load(*its, None, moments) for n, its in given.items()})
    assert len(prompts) == 10 and len(list(folder.rglob("*.png"))) == len(pairs)
    for pair in pairs:
        ours, theirs = (media.read_image(draw.file(place, pair)) for place in (folder, whole.compare))
        assert np.array_equal(ours, theirs)
    assert len(list(half.compare.rglob("*.png"))) == 30  # nothing of the held-out take went back into the artifact


def test_the_second_pass_shows_the_same_pairs_with_every_side_changed(takes: dict[str, Path], tmp_path: Path) -> None:
    first, key, pairs = make(takes, tmp_path / "1", frames=takes["other"])
    second, other_key, turned = make(takes, tmp_path / "2", swapped=True, frames=takes["other"])
    assert key.notes != other_key.notes
    for pair, back in zip(pairs, turned, strict=True):
        assert (pair.name, pair.judge) == (back.name, back.judge) and {pair.side, back.side} == {"left", "right"}
        assert all(map(np.array_equal, halves(first, pair), halves(second, back)))


def test_a_render_without_the_shown_frames_is_refused(takes: dict[str, Path], tmp_path: Path) -> None:
    late = {**PARAMS, "windows": {**WINDOWS, "d": [16, 17, 18, 40]}}
    inputs = {name: takes[name] for name in ("clip", "masks", "clip2", "masks2")}
    with pytest.raises(Refused, match="clip_too_short"):
        call(sheets, inputs, tmp_path, late)
