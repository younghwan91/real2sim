"""`track.place` and `track.hanging` against drawn clips with known poses: `drawn_weight`, and the pillow of `synth`."""

from dataclasses import replace

import numpy as np
import pytest
from drawn_weight import make

from real2sim.contract import Clip, Masks, Poses, Refused, call, geom
from real2sim.track.modules import place, whole

PRINT = {"frame": 10, "box": [160, 36, 204, 58]}


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    return make(tmp_path_factory.mktemp("first"))


@pytest.fixture(scope="module")
def second(tmp_path_factory):
    """The same things filmed again: they hang and lie elsewhere, and the film ends before anything is touched."""
    return make(
        tmp_path_factory.mktemp("second"), frames=10, still=2, x=-0.02, y=0.97, yaw=-9, oval=(0.278, 0.97, 15), seed=1
    )


@pytest.fixture(scope="module")
def placed(first, tmp_path_factory):
    return call(place, _inputs(first), tmp_path_factory.mktemp("place"), {"last": first.touch - 2, "print": PRINT})


def _inputs(drawn, *names) -> dict:
    return {name: drawn.dir(name) for name in names or ("clip", "masks", "camera", "assets", "poses")}


def _off(found: Poses, true: Poses, i: str = "weight") -> np.ndarray:
    """(F, 6) mm and degrees."""
    n = len(found.frames)
    turn = geom.quat_to_rotvec(geom.quat_mul(found.quat[i], geom.quat_conj(true.quat[i][:n])))
    return np.c_[1e3 * (found.pos[i] - true.pos[i][:n]), np.degrees(turn)]


def _good(off: np.ndarray, sigma: np.ndarray) -> None:
    across, along, lean, turn = off[:, [0, 2]], off[:, 1], off[:, 3:5], off[:, 5]
    assert np.isfinite(off).all()
    assert np.abs(across).max() < 0.5 and np.median(np.abs(across)) < 0.2  # 1 px is 2.3 mm here
    assert np.abs(along).max() < 5
    assert (
        np.abs(lean).max() < 1.5 and np.median(np.abs(lean)) < 0.3
    )  # towards the camera is what one picture knows least
    assert np.abs(turn).max() < 3 and np.ptp(turn) < 1.5  # the print ties the frames to each other
    assert (np.abs(off) < 2 * sigma).mean() > 0.9


def test_place_needs_no_start(first, placed):
    found = Poses.load(placed.outputs["poses"])
    assert found.frames[-1] == first.touch - 2 and found.readout_s == 0.030
    _good(_off(found, first.poses), found.sigma("weight") * _units())
    true = np.polyfit(first.poses.t[4 : first.touch - 1], first.poses.pos["weight"][4 : first.touch - 1], 1)[0]
    seen = np.polyfit(found.t[4:], found.pos["weight"][4:], 1)[0]
    assert np.abs(1e3 * (seen - true))[[0, 2]].max() < 1.5  # mm/s, of 90


def test_all_frames_also_when_the_foot_is_hidden(first, placed, tmp_path):
    job = call(whole, _inputs(first) | {"poses": placed.outputs["poses"]}, tmp_path, {"print": PRINT})
    found = Poses.load(job.outputs["poses"])
    assert len(found.frames) == 22
    _good(_off(found, first.poses), found.sigma("weight") * _units())
    assert np.isfinite(found.pos["oval"][: first.touch - 1]).all()


def test_another_take_takes_the_print_from_the_first(first, second, placed, tmp_path):
    """Nobody says where the print is in the second one, and the lying thing has been moved."""
    known = {f"known_{name}": first.dir(name) for name in ("clip", "masks")} | {"known_poses": placed.outputs["poses"]}
    inputs = _inputs(second, "clip", "masks") | _inputs(first, "camera", "assets", "poses") | known
    job = call(place, inputs | {"camera": second.dir("camera")}, tmp_path, {"last": 9, "print": PRINT})
    found = Poses.load(job.outputs["poses"])
    off = _off(found, second.poses)
    _good(off, found.sigma("weight") * _units())
    lies = _off(found, second.poses, "oval")[0]
    assert np.abs(lies[:2]).max() < 1.5 and abs(lies[5]) < 1  # it was moved by 8 mm, 10 mm and 3 degrees
    assert job.notes["oval_moved_mm_deg"][0] == pytest.approx(8, abs=1.5)


def test_nothing_after_last_is_read(first, placed, tmp_path, monkeypatch):
    clip, asked = Clip.load(first.dir("clip")), []
    monkeypatch.setattr(
        Clip, "read", lambda self, start=0, stop=None, step=1, size=None: asked.append(stop) or _read(self, start, stop)
    )
    call(place, _inputs(first), tmp_path, {"last": 8, "print": None})
    assert asked and max(asked) == 9 < len(clip)


_read = Clip.read


@pytest.mark.parametrize(
    ("code", "params", "change"),
    [
        ("last_unknown", {"last": None}, None),
        ("no_shutter", {}, ("clip", {"readout_s": None})),
        ("moving_camera", {}, ("clip", {"static_camera": False})),
        ("object_not_seen", {}, ("masks", "empty")),
        ("masks_missing", {}, ("masks", "late")),
        ("print_not_seen", {"print": {"frame": 10, "box": [300, 10, 340, 30]}}, None),
    ],
)
def test_refusals(first, tmp_path, code, params, change):
    inputs = _inputs(first)
    if change:
        name, how = change
        value = (Clip if name == "clip" else Masks).load(inputs[name])
        if how == "empty":
            how = {"bits": value.bits | {"weight": 0 * value.bits["weight"]}}
        if how == "late":
            how = {"frames": value.frames[3:], "bits": {i: bits[3:] for i, bits in value.bits.items()}}
        replace(value, **how).save(tmp_path / name)
        inputs[name] = tmp_path / name
    with pytest.raises(Refused) as refused:
        call(place, inputs, tmp_path / "out", {"last": 12, "print": None} | params)
    assert refused.value.code == code


def test_a_turn_that_the_outline_cannot_tell_is_refused(second, tmp_path):
    """Seen from the front, a ball with a ring on top looks the same turned to the left and to the right."""
    with pytest.raises(Refused, match="turn_unknown"):
        call(place, _inputs(second), tmp_path, {"last": 9, "print": None})


def test_half_of_what_is_known_is_refused(first, tmp_path):
    with pytest.raises(Refused, match="known_incomplete"):
        call(place, _inputs(first) | {"known_clip": first.dir("clip")}, tmp_path, {"last": 12})


def test_the_drawn_pillow(truth_pillow, tmp_path):
    """Another renderer, a weight without a print, and a pillow that closes around its foot."""
    truth, true = truth_pillow, truth_pillow.load("poses")
    last = int(np.flatnonzero(np.isfinite(true.pos["pillow"][:, 0]))[-1]) - 1
    inputs = {name: truth.dir(name) for name in ("clip", "masks", "camera", "assets", "poses")}
    start = call(place, inputs, tmp_path / "place", {"last": last})
    found = Poses.load(call(whole, inputs | {"poses": start.outputs["poses"]}, tmp_path / "whole").outputs["poses"])
    off, sigma = np.abs(_off(found, true, "kettlebell")), found.sigma("kettlebell") * _units()
    assert np.isfinite(off).all()
    assert np.median(off[:, [0, 2]]) < 0.2 and np.median(off[:, 1]) < 1.5 and np.median(off[:, 3:5]) < 0.4
    # At the end only a piece of the outline is left, and how far away the weight is can no longer be told: it has to say so.
    assert (off < 2 * sigma).mean() > 0.97 and (off < 3 * sigma).all()
    assert sigma[-12:, 1].max() > 1.5 * sigma[0, 1]
    lies = _off(Poses.load(start.outputs["poses"]), true, "pillow")[0]
    assert np.abs(lies[:2]).max() < 1.5 and abs(lies[5]) < 1


def _units() -> np.ndarray:
    return np.r_[np.full(3, 1e3), np.full(3, np.degrees(1))]
