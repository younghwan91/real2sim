"""Small things on a table that fills the picture: no wall and no horizon, a ball of 34 mm and a box of 50. In frame 10 the ball is at the top of
its bounce, from 37 on everything lies still."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Clip, geom, media
from real2sim.light import fit, rays

WINDOWS = [[10, 11], [37, 42]]
SUN = (298, 18)  # degrees: from low at the side, so that the camera sees the shadows


@pytest.fixture(scope="module")
def seen(synth):
    """Everything that `light.fit` is given but the wall."""
    truth = synth("slide_bounce", size=(640, 360), views=(), sun=SUN)
    given = [truth.load(name) for name in ("clip", "masks", "camera", "assets", "poses", "appearance")]
    given[3] = replace(given[3], items=[a for a in given[3].items if a.role != "background"])
    return given


def test_the_table_tells_how_much_brighter_the_second_picture_is(seen, tmp_path):
    clip, *others = seen
    frames = clip.read(0, len(clip))
    darker = np.concatenate([frames[:20], (frames[20:] * 0.97).astype(np.uint8)])
    media.write_video(tmp_path / "clip.mp4", darker, 30)
    clip = Clip(tmp_path / "clip.mp4", clip.size, clip.t, static_camera=True)
    assert fit.bench(clip, *others, WINDOWS).exposure == pytest.approx(0.97**2.2, abs=0.01)


@pytest.fixture(scope="module")
def later(seen):
    """In the first window nothing has come in yet."""
    clip, masks, camera, assets, poses, look = seen
    bits = {i: np.where(np.arange(len(clip))[:, None, None] < 20, 0, x) for i, x in masks.bits.items()}
    gone = {i: np.where(poses.t[:, None] < poses.t[20], np.nan, x) for i, x in poses.pos.items()}
    return fit.bench(clip, replace(masks, bits=bits), camera, assets, replace(poses, pos=gone), look, WINDOWS)


def test_an_empty_table_before_the_event_is_the_other_picture(later):
    bench = replace(later, exposure=0.9)
    assert bench.windows == [(37, 42), (10, 11)] and bench.stills[0].frame > 36
    assert [bench.brightness(f) for f in (0, 10, 11, 40)] == [0.9, 0.9, 1.0, 1.0]


def test_a_table_that_was_seen_empty_is_not_cleaned(seen, later):
    """Its picture is the plate. Mixed with what the shadows of the other window leave of it, it showed the contours of those shadows."""
    look = seen[-1]
    assert fit.scrub(later, look, 3)[0] is look


def test_where_nothing_lies_still_before_the_event_a_calm_frame_is_the_other_picture(seen):
    """One in which things are elsewhere and nearly stand: of those just before the end, with everything in its last place, there are many."""
    ((first, stop), last) = fit.bench(*seen, [[], [37, 42]]).windows
    assert 9 <= first <= 11 and stop == first + 1 and last == (37, 42)
    assert fit.bench(*seen, [[], [37, 42]], since=0.5).windows[0][0] >= 15, "before that a hand may be in the picture"


def test_behind_the_end_of_the_table_there_is_none(seen):
    """What is seen there is a wall that nobody has told us of. Taken for table, its light made the lamps go out."""
    clip, masks, camera, assets, poses, look = seen
    end = replace(assets, support=[[1.0, 0.8], [-1.0, 0.8], [-1.0, 0.0], [1.0, 0.0]])
    shown = fit.bench(clip, masks, camera, end, poses, look, WINDOWS).look(camera.size, {})
    table = shown.owner == rays.SUPPORT
    assert table.any() and shown.point[table][:, 1].max() < 0.8 and not table[:20].any()


def test_a_small_shadow_tells_where_the_lamp_stands(seen):
    """Of 1500 places spread over the table too few lie in it."""
    look, _ = fit.first(fit.bench(*seen, WINDOWS), seen[-1])
    lamp = max((light for light in look.lights if light.kind == "area"), key=lambda light: max(light.radiance))
    x, y, z = geom.quat_to_mat(np.array(lamp.quat))[:, 2]
    assert np.degrees(np.arctan2(y, x)) % 360 == pytest.approx(SUN[0], abs=6)
    assert np.degrees(np.arcsin(z)) == pytest.approx(SUN[1], abs=6)
