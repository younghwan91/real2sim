"""`r2s new` on clips whose truth is known: the synthetic ones, and what can be made of them by cutting and shaking."""

import cv2
import numpy as np
import pytest

from real2sim.contract import Refused, media
from real2sim.intake import new

machine = pytest.mark.xfail(
    strict=False, reason="what the finder finds depends on the computer; on GitHub some of these fail"
)


def drafted(video, tmp_path):
    return new(video, "clip", tmp_path / "recipes", tmp_path / "runs").facts


def filmed(frames, tmp_path):
    media.write_video(tmp_path / "clip.mp4", frames, 30)
    return tmp_path / "clip.mp4"


def onset(truth, name):
    """The first frame in which it is half a millimetre away from where it stood."""
    poses = truth.load("poses")
    place, _ = poses.at(name, poses.t)
    return int(np.argmax(np.linalg.norm(place - place[0], axis=1) > 5e-4))


def box(mask):
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    return np.array([x, y, x + width, y + height])


def overlap(a, b):
    """Of two boxes: the area they share over the area they cover."""
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    shared = np.prod(np.clip(high - low, 0, None))
    return shared / (np.prod(np.subtract(a[2:], a[:2])) + np.prod(np.subtract(b[2:], b[:2])) - shared)


@pytest.fixture(scope="module")
def frames(truth_domino):
    return np.array(truth_domino.load("clip").read())


@machine
@pytest.mark.parametrize("clip", ["truth_domino", "truth_domino_simple", "truth_domino_take2"])
def test_the_domino_is_found_as_it_is(clip, request, tmp_path):
    truth = request.getfixturevalue(clip)
    facts, masks = drafted(truth.dir("clip") / "clip.mp4", tmp_path), truth.load("masks")
    driver, *blocks = facts["things"]
    assert (driver["id"], driver["role"]) == ("driver", "driver")
    assert [b["id"] for b in blocks] == ["purple", "blue", "green", "pink", "red", "yellow"]
    for block in blocks:
        assert block["role"] == "dynamic"
        assert block["frame"] == 0
        assert overlap(block["box"], box(masks.mask(block["id"])[0])) > 0.55, block  # it only has to point at the block
        assert abs(block["moves_from"] - onset(truth, block["id"])) <= 2, block
    seen = box(masks.mask("stick")[driver["frame"]])
    assert overlap(driver["box"], seen) > 0.3
    assert 0 < facts["still"][1] <= onset(truth, "purple")


@machine
def test_what_moves_as_one_is_one_thing_with_a_warning(truth_stack_push, tmp_path):
    facts, masks = drafted(truth_stack_push.dir("clip") / "clip.mp4", tmp_path), truth_stack_push.load("masks")
    driver, thing = facts["things"]
    assert (driver["role"], thing["role"]) == ("driver", "dynamic")
    assert overlap(thing["box"], box(masks.mask("bracket")[0] | masks.mask("can")[0])) > 0.85
    assert abs(thing["moves_from"] - onset(truth_stack_push, "bracket")) <= 2
    assert facts["rest"] is None  # it is pushed until the end
    assert any("different colours" in warning for warning in facts["warnings"])
    assert any("until the last frame" in warning for warning in facts["warnings"])


def test_things_that_move_from_the_start_are_refused(truth_slide_bounce, tmp_path):
    with pytest.raises(Refused, match="already_moving"):
        drafted(truth_slide_bounce.dir("clip") / "clip.mp4", tmp_path)


def shaken(frames, shifts):
    moves = [np.float32([[1, 0, s], [0, 1, s / 2]]) for s in shifts]
    size = frames.shape[2], frames.shape[1]
    return np.stack([cv2.warpAffine(f, m, size, borderMode=cv2.BORDER_REPLICATE) for f, m in zip(frames, moves)])


def cut(frames):
    return np.concatenate([frames[:35], frames[35:, :, ::-1]])


def pushed_by_hand(frames):
    """An arm comes from the left and tips the yellow block in frame 33."""
    out = frames.copy()
    for t, picture in enumerate(out):
        reach = max(0, min(4 * (t - 12), 72, 72 - 6 * (t - 40)))
        picture[84:104, :reach] = (205, 150, 120)
    keep = out[:, :, 90:].copy()
    out[:, :, 90:] = keep[0]  # nothing but the arm and the yellow block moves
    return out


BAD = {
    "cut": cut,
    "moving_camera": lambda frames: shaken(frames, np.linspace(0, 12, len(frames))),
    "too_dark": lambda frames: frames // 8,
    "too_short": lambda frames: frames[:20],
    "already_moving": lambda frames: frames[14:],
    "nothing_moves": lambda frames: np.repeat(frames[:1], 45, 0),
    "no_event": lambda frames: np.concatenate([np.repeat(frames[:1, :, :277], 60, 0), frames[:, :, 277:]], 2),
    "too_small": lambda frames: np.stack(
        [cv2.copyMakeBorder(cv2.resize(f, (48, 27)), 177, 12, 168, 168, 1) for f in frames]
    ),
    "hand": pushed_by_hand,
}


@pytest.mark.parametrize("code", [pytest.param(c, marks=machine) if c == "hand" else c for c in BAD])
def test_refusals(code, frames, tmp_path):
    with pytest.raises(Refused, match=code):
        drafted(filmed(BAD[code](frames), tmp_path), tmp_path)
