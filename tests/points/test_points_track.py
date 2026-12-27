from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Clip, Masks, ObjectInfo, Refused, Tracks, call, media
from real2sim.points import modules, network, robotracker

SOFT = {"things": ["sheet", "ball"], "count": 100, "start": 0}
KEPT = Path(__file__).parents[2] / "data" / "clips" / "mock-soft" / "robotracker-1.npy"


def judged(tracks: Tracks, film, thing: str) -> tuple[np.ndarray, np.ndarray]:
    """Errors (M, 2) px of the places on a thing where they are said to be seen and do show, and their sigma."""
    on = tracks.object == tracks.objects.index(thing)
    true, shown = film.follow(thing, tracks.uv[0, on], 0)
    seen = tracks.visible[:, on] & shown
    seen[0] = False
    return (tracks.uv[:, on] - true)[seen], tracks.sigma[:, on][seen]


@pytest.fixture(scope="module")
def played_back(soft, soft_inputs, tmp_path_factory):
    """The module with RoboTracker (Apache-2.0), whose answers for this film were kept from a run on a GPU; and which places those
    are answers for. Another ffmpeg makes another file of the same pictures, and some places are then chosen a few px
    beside the stored ones: the stand-in does not see them."""
    if not KEPT.exists():
        pytest.skip("uv run python scripts/dev/fetch_clip.py mock-soft")
    kept = np.load(KEPT) / (64, 64, 1000)
    x0, y0, x1, y1 = network.around(soft.masks["sheet"] | soft.masks["ball"], robotracker.SIZE)
    zoom = np.array(robotracker.SIZE) / (x1 - x0, y1 - y0)

    def run(clip, places):
        assert len(clip) == len(kept)
        nearest, known = answered(places / zoom + (x0, y0))
        mine = kept[:, nearest]
        return places + (mine[..., :2] - mine[0, :, :2]) * zoom, mine[..., 2] * known

    def answered(uv):
        away = np.linalg.norm(uv[:, None] - kept[0, :, :2], axis=-1)
        return away.argmin(1), away.min(1) < 3.1  # px; places lie on whole pixels, so rounding decides nothing here

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(robotracker, "load", lambda: run)
        job = call(modules.with_robotracker, soft_inputs, tmp_path_factory.mktemp("track"), SOFT)
    tracks = Tracks.load(job.outputs["tracks"])
    known = answered(tracks.uv[0])[1]
    assert known.mean() > 0.85, "this is another film than the one the answers belong to"
    return job, tracks, known


def test_the_tracks_are_where_the_truth_is_and_the_sigma_says_how_far_off(soft, played_back):
    _, tracks, _ = played_back
    for thing, median, most in (("sheet", 0.06, 0.3), ("ball", 0.3, 2.5)):
        off, sigma = judged(tracks, soft, thing)
        away = np.linalg.norm(off, axis=1)
        assert np.median(away) < median and np.percentile(away, 95) < most, thing
        share = np.abs(off) / sigma[:, None]
        assert 0.6 < np.mean(share < 1) < 0.85 and np.mean(share < 2) > 0.9, thing


def test_places_that_something_passed_in_front_of_are_found_again(soft, played_back):
    _, tracks, known = played_back
    on = known & (tracks.object == 0)
    assert not tracks.visible[:, on].all(0).any()  # the bar hid every one of them
    assert tracks.visible[-1, on].mean() > 0.95
    hidden = np.isfinite(tracks.uv[:, on, 0]) & ~tracks.visible[:, on]
    assert hidden.any() and np.median(tracks.sigma[:, on][hidden]) > 5 * np.median(tracks.sigma[:, on][~hidden])


def test_the_job_says_what_was_chosen_refused_and_kept(played_back):
    job, tracks, known = played_back
    assert job.notes["tracker"] == "robotracker" and job.notes["start"] == {"sheet": 0, "ball": 0}
    assert job.notes["chosen"]["sheet"] == (tracks.object == 0).sum() and job.notes["refused"]["sheet"] > 5
    assert 0 < job.notes["kept"]["ball"] <= job.notes["chosen"]["ball"]
    assert tracks.moves[known & (tracks.object == 1)].all() and not tracks.visible[-1, ~known].any()


def test_lucas_kanade_needs_no_network_and_loses_what_is_hidden(soft, soft_inputs, tmp_path):
    job = call(modules.with_lucas_kanade, soft_inputs, tmp_path, {"things": ["card", "sheet"], "count": 60, "least": 0})
    tracks = Tracks.load(job.outputs["tracks"])
    off, sigma = judged(tracks, soft, "sheet")
    assert np.median(np.linalg.norm(off, axis=1)) < 0.06
    assert 0.6 < np.mean(np.abs(off) < sigma[:, None]) < 0.85 and np.mean(np.abs(off) < 2 * sigma[:, None]) > 0.9
    assert not tracks.visible[-1].any() and np.isnan(tracks.uv[-1]).all()
    assert not tracks.moves[tracks.object == 0].any()
    with pytest.raises(Refused, match=r"too_few_points.*card only 0 could be told"):
        call(modules.with_lucas_kanade, soft_inputs, tmp_path / "strict", {"things": ["card"], "count": 60})


@pytest.fixture
def plain(tmp_path):
    """A grey clip of 6 frames, `wall` without anything on it."""
    frames = np.clip(np.random.default_rng(0).normal(120, 1, (6, 72, 96, 3)), 0, 255).astype(np.uint8)
    media.write_video(tmp_path / "grey.mp4", frames, 30)
    clip = Clip(tmp_path / "grey.mp4", (96, 72), np.arange(6) / 30, static_camera=True)
    bits = {"wall": Masks.pack(np.ones((6, 72, 96), bool)), "ghost": Masks.pack(np.zeros((6, 72, 96), bool))}
    masks = Masks([ObjectInfo(i, i, "dynamic") for i in bits], (96, 72), np.arange(6), bits)
    return clip, masks


@pytest.mark.parametrize(
    ("code", "clip_has", "masks_have", "things"),
    [
        ("too_few_points", {}, {}, ["wall"]),
        ("not_seen", {}, {}, ["ghost"]),
        ("moving_camera", {"static_camera": False}, {}, ["wall"]),
        ("masks_missing", {}, {"frames": np.arange(5)}, ["wall"]),
    ],
)
def test_what_cannot_be_followed_is_refused(plain, tmp_path, code, clip_has, masks_have, things):
    clip, masks = plain
    if masks_have:
        masks_have = masks_have | {"bits": {name: bits[:5] for name, bits in masks.bits.items()}}
    inputs = {
        "clip": replace(clip, **clip_has).save(tmp_path / "clip"),
        "masks": replace(masks, **masks_have).save(tmp_path / "masks"),
    }
    with pytest.raises(Refused, match=code):
        call(modules.with_lucas_kanade, inputs, tmp_path / "out", {"things": things})


def test_a_thing_or_a_frame_that_is_not_there_is_a_mistake_in_the_recipe(soft_inputs, tmp_path):
    with pytest.raises(ValueError, match="do not name cloth; they name card, sheet, ball"):
        call(modules.with_lucas_kanade, soft_inputs, tmp_path, {"things": ["cloth"]})
    with pytest.raises(ValueError, match="start is 60; the clip has the frames 0 to 59"):
        call(modules.with_lucas_kanade, soft_inputs, tmp_path, {"start": 60})
