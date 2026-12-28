import numpy as np
import pytest

from real2sim.contract import Appearance, CameraProfile, geom, look

H, W = 40, 60


def scene(**profile: object) -> Appearance:
    plate = np.full((H, W, 3), 0.2, np.float32)
    plate[:, ::2] = 0.3  # fine detail the real lens already softened
    return Appearance(camera=CameraProfile(**profile), plate=plate, plate_count=np.ones((H, W), int))


def layers(**given: object) -> look.Layers:
    empty = {k: np.zeros((H, W, 3), np.float32) for k in ("color", "gloss0", "gloss1")}
    white = np.ones((H, W, 3), np.float32)
    return look.Layers(**{**empty, "alpha": np.zeros((H, W)), "lit": white, "open": white, **given})


def linear(made: look.Layers, s: Appearance, seed: int = 0) -> np.ndarray:
    return s.camera.to_linear(look.finish(made, s, seed))


def test_an_empty_scene_is_the_plate_untouched_by_the_lens() -> None:
    s = scene(psf_px=1.2, vignette=[-0.3, 0, 0], sharpen=0.5, gain=[0.5, 0.5, 0.5])
    np.testing.assert_allclose(linear(layers(), s), s.plate, atol=1e-4)
    for strength in (0.1, 0.4):  # also where the rendered reflection is brighter than the plate
        mirror = np.full((H, W, 3), strength, np.float32)
        np.testing.assert_allclose(linear(layers(gloss0=mirror, gloss1=mirror), s), s.plate, atol=1e-4)


def test_a_thing_covers_the_plate_and_is_blurred_at_its_edge() -> None:
    alpha = np.zeros((H, W), np.float32)
    alpha[10:30, 20:40] = 1
    s = scene(psf_px=1.0)
    out = linear(layers(color=alpha[..., None] * [0.8, 0.1, 0.1], alpha=alpha), s)
    np.testing.assert_allclose(out[20, 30], [0.8, 0.1, 0.1], atol=1e-3)
    assert 0.3 < out[20, 20, 0] < 0.7, "half covered at the edge"
    np.testing.assert_allclose(out[5, 5], s.plate[5, 5], atol=1e-4)


def test_a_shadow_leaves_what_the_surface_mirrors() -> None:
    s = scene()
    half = np.full((H, W, 3), 0.5)
    np.testing.assert_allclose(linear(layers(lit=half), s), 0.5 * s.plate, atol=1e-4)
    np.testing.assert_allclose(linear(layers(lit=0.1 * half, open=0.1 * layers().open), s), 0.5 * s.plate, atol=1e-4)
    mirror = np.full((H, W, 3), 0.1, np.float32)
    out = linear(layers(lit=half, gloss0=mirror, gloss1=2 * mirror), s)
    np.testing.assert_allclose(out, (s.plate - 0.1) * 0.5 + 0.2, atol=1e-4)
    dark = np.zeros((H, W, 3), np.float32)
    np.testing.assert_allclose(
        linear(layers(lit=dark, open=dark), s), s.plate, atol=1e-4, err_msg="no light, no shadow"
    )


def test_a_reflection_that_is_hidden_never_leaves_a_hole() -> None:
    s = scene()
    strong, none = np.full((H, W, 3), 0.8, np.float32), np.zeros((H, W, 3), np.float32)
    half = linear(layers(gloss0=strong, gloss1=strong / 2), s)
    np.testing.assert_allclose(half, s.plate / 2, atol=1e-4, err_msg="rendered brighter than the plate: a share of it")
    weak = np.full((H, W, 3), 0.1, np.float32)
    np.testing.assert_allclose(linear(layers(gloss0=weak, gloss1=none), s), s.plate - 0.1, atol=1e-4)
    np.testing.assert_allclose(linear(layers(gloss0=none, gloss1=weak), s), s.plate + 0.1, atol=1e-4)


def test_lamps_add_up_to_the_picture_with_all_of_them() -> None:
    rng = np.random.default_rng(0)
    names = ("color", "lit", "open", "gloss0", "gloss1")
    lamps = [look.Layers(alpha=np.ones((H, W)), **{n: rng.random((H, W, 3)) for n in names}) for _ in range(3)]
    radiance = np.array([[2.0, 1.0, 0.5], [0.0, 0.0, 0.0], [1.0, 1.0, 3.0]])
    both = look.mix(lamps, radiance)
    want = (lamps[0].lit * radiance[0] + lamps[2].lit * radiance[2]) / (
        lamps[0].open * radiance[0] + lamps[2].open * radiance[2]
    )
    np.testing.assert_allclose(both.shadow, want, rtol=1e-4)
    np.testing.assert_allclose(look.mix(lamps, [1, 0, 0]).color, lamps[0].color, rtol=1e-6)


def test_noise_has_the_asked_variance_and_repeats_with_the_seed() -> None:
    p = CameraProfile(noise=[0.0, 1e-4], noise_corr_px=0.6)
    a, b = (look.noise(np.full((200, 200, 3), 0.2, np.float32), p, s) for s in (1, 2))
    assert a.std() == pytest.approx(1e-2, rel=0.02) and not np.allclose(a, b)
    np.testing.assert_array_equal(a, look.noise(np.full((200, 200, 3), 0.2, np.float32), p, 1))


def test_frozen_noise_stands_still_and_spares_the_plate() -> None:
    alpha = np.zeros((H, W), np.float32)
    alpha[10:30, 20:40] = 1
    made = layers(color=alpha[..., None] * 0.5, alpha=alpha)
    fresh, frozen = (scene(noise=[0.0, 1e-3], noise_frozen=f) for f in (False, True))
    assert not np.allclose(look.finish(made, fresh, 1), look.finish(made, fresh, 2))
    out = linear(made, frozen, 1)
    np.testing.assert_array_equal(out, linear(made, frozen, 2))
    np.testing.assert_allclose(out[:10], frozen.plate[:10], atol=1e-4)
    assert out[10:30, 20:40].std() > 0.02


@pytest.mark.parametrize("sigma", [0.2, 0.42, 0.59, 0.61, 1.0, 2.5])
def test_a_blur_is_as_wide_as_asked(sigma: float) -> None:
    point = np.zeros((41, 41), np.float32)
    point[20, 20] = 1
    row = look.blur(point, sigma).sum(0)
    assert row.sum() == pytest.approx(1, abs=1e-5)
    assert np.sqrt((row * (np.arange(41) - 20) ** 2).sum()) == pytest.approx(sigma, rel=0.02)


def test_colour_is_softer_than_brightness_as_a_codec_keeps_it() -> None:
    alpha = np.zeros((H, W), np.float32)
    alpha[:, 30:] = 1
    made = layers(color=alpha[..., None] * geom.srgb_to_linear(np.array([0.7, 0.3, 0.35])), alpha=alpha)
    sharp, soft = (look.finish(made, scene(psf_px=0.5, chroma_px=c), 0) for c in (0.0, 0.85))
    grey = np.array([0.2126, 0.7152, 0.0722])
    np.testing.assert_allclose(soft @ grey, sharp @ grey, atol=1e-5)
    widths = []
    for picture in (sharp, soft):
        step = np.diff((picture[..., 0] - picture @ grey)[20])  # of the red over the grey, across the edge
        at = np.arange(len(step))
        widths.append(np.average((at - np.average(at, weights=step)) ** 2, weights=step))
    assert widths[1] - widths[0] == pytest.approx(0.85**2, rel=0.03)
    np.testing.assert_array_equal(soft[:, :20], sharp[:, :20], err_msg="the plate has been through the codec already")


def test_a_measured_curve_is_inverted() -> None:
    p = CameraProfile(curve=list((np.arange(256) / 255) ** 2.2))
    levels = np.arange(256) / 255
    np.testing.assert_allclose(p.to_display(p.to_linear(levels)), levels, atol=1e-6)


def test_a_strong_colour_is_cut_after_the_shine_is_added() -> None:
    p = CameraProfile(colors=geom.P3_TO_SRGB)
    levels = np.random.default_rng(0).random((50, 3)).astype(np.float32)
    np.testing.assert_allclose(p.to_display(p.to_linear(levels)), levels, atol=1e-4)
    yellow, shine = np.array([0.6, 0.45, 0.01], np.float32), 0.03
    assert p.recorded(yellow)[2] < -shine, "the file has no such colour"
    assert p.to_display(yellow + shine)[2] == 0, "still 0 with the shine on it, as in a real picture"
    assert CameraProfile().to_display(np.clip(p.recorded(yellow), 0, 1) + shine)[2] > 0.15, (
        "a paint in file numbers turns pale"
    )
    np.testing.assert_allclose(p.to_display(np.full(3, 0.2)), CameraProfile().to_display(np.full(3, 0.2)), atol=1e-3)
    assert Appearance(camera=p).check() == []
    assert Appearance(camera=CameraProfile(colors=[[1, 0, 0], [0, 1, 0], [0, 0, 2]])).check()


def test_noise_is_that_of_the_file_whatever_the_scene_colours() -> None:
    noisy = [scene(noise=[0.0, 1e-4], **more) for more in ({}, {"colors": geom.P3_TO_SRGB})]
    for s in noisy:
        s.plate = s.camera.to_linear(np.full((H, W, 3), 0.5, np.float32))
    a, b = (look.finish(layers(), s, 3) for s in noisy)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_rows_are_exposed_one_after_another_around_the_frame_time() -> None:
    t = geom.row_time(1.0, np.array([0.5, 360.0, 719.5]), 720, 0.03)
    np.testing.assert_allclose(t, [1 - 0.015, 1.0, 1 + 0.015], atol=5e-5)


def test_a_clip_whose_exposure_drifts_comes_back() -> None:
    drift = 1 + 0.13 * np.linspace(0, 1, 5)[:, None] * [1.0, 0.98, 1.02]
    alpha = np.zeros((H, W), np.float32)
    alpha[10:30, 20:40] = 1
    made = layers(color=alpha[..., None] * [0.5, 0.3, 0.1], alpha=alpha)
    still = scene(psf_px=0.42, vignette=[-0.1, 0, 0], gain=[0.9, 1.0, 1.1], colors=geom.P3_TO_SRGB)
    moving = scene(**{**vars(still.camera), "gain_t": drift.tolist()})
    steady = linear(made, still)
    for f, gain in enumerate(drift):
        shown = moving.camera.to_linear(look.finish(made, moving, 0, frame=f))
        np.testing.assert_allclose(shown / gain, steady, atol=1e-4, err_msg="plate and things alike")
    with pytest.raises(ValueError, match="say which frame"):
        look.finish(made, moving, 0)
    np.testing.assert_array_equal(look.finish(made, still, 0, frame=3), look.finish(made, still, 0))


def test_an_exposure_is_a_positive_colour_for_every_frame() -> None:
    assert scene(gain_t=[[1.0, 1, 1], [1.1, 1.1, 1.1]]).check() == []
    assert scene(gain_t=[[1.0, 1, 0]]).check() == ["camera.gain_t must be positive"]
    assert "camera.gain_t has shape" in scene(gain_t=[[1.0, 1]]).check()[0]


def test_a_sensor_that_is_full_takes_no_more_light():
    """Red is full first, so a lamp turns cyan in the file, before the file's own colours are made of it."""
    camera = CameraProfile(limit=[0.4, 0.9, 1.0])
    np.testing.assert_allclose(camera.recorded(np.array([3.0, 3.0, 3.0], np.float32)), [0.4, 0.9, 1.0])
    np.testing.assert_allclose(camera.recorded(np.array([0.2, 0.2, 0.2], np.float32)), [0.2, 0.2, 0.2])
    assert Appearance(camera=CameraProfile(limit=[1.0, 0.0, 1.0])).check() == [
        "camera.limit is one positive number for each colour, not [1.0, 0.0, 1.0]"
    ]


def test_a_full_sensor_is_softened_and_not_a_soft_picture_cut():
    """The edge of a bright thing has half the light at which the sensor was full, in every colour; a cut after the blur would leave all of it."""
    bright, seen = np.zeros((9, 40, 3), np.float32), np.zeros((9, 40), np.float32)
    bright[:, 20:], seen[:, 20:] = 5.0, 1.0
    nothing = np.zeros((9, 40, 3), np.float32)
    camera = CameraProfile(limit=[0.4, 0.8, 0.8], psf_px=1.5)
    dark = Appearance(camera=camera, plate=nothing, plate_count=np.ones((9, 40), int))
    lamp = Appearance(camera=camera, plate=bright, plate_count=np.ones((9, 40), int))
    over = look.Layers(bright, seen, nothing, nothing, nothing, nothing)
    edge = geom.srgb_to_linear(look.finish(over, dark, 0)[4, 19:21]).mean(0)
    np.testing.assert_allclose(edge, [0.2, 0.4, 0.4], rtol=0.02)
    before = look.Layers(
        nothing, 1 - seen, nothing, nothing, nothing, nothing
    )  # a dark thing before a bright place of the plate
    edge = geom.srgb_to_linear(look.finish(before, lamp, 0)[4, 20:22])
    assert (edge[0] < [0.36, 0.72, 0.72]).all() and (edge[1] < camera.limit).all()


def test_what_stands_before_the_car_is_over_it():
    front = np.zeros((4, 4, 4), np.float32)
    front[1, 1] = [0.1, 0.1, 0.1, 0.5]  # half covered by something dark
    plate, seen = np.full((4, 4, 3), 0.2, np.float32), np.ones((4, 4), np.float32)
    made = Appearance(plate=plate, plate_count=np.ones((4, 4), int), front=front)
    nothing = np.zeros((4, 4, 3), np.float32)
    drawn = geom.srgb_to_linear(look.finish(look.Layers(4 * plate, seen, nothing, nothing, nothing, nothing), made, 0))
    np.testing.assert_allclose(drawn[1, 1], 0.5, rtol=1e-3)
    np.testing.assert_allclose(drawn[0, 0], 0.8, rtol=1e-3)


def test_smoke_lies_over_the_car_and_the_hall_but_not_over_what_stands_before_both():
    front, haze = np.zeros((2, 4, 4, 4), np.float32)
    front[1, 1], haze[1] = [0.0, 0.0, 0.0, 1.0], [0.1, 0.1, 0.1, 0.25]
    plate, seen = np.full((4, 4, 3), 0.2, np.float32), np.zeros((4, 4), np.float32)
    seen[:, :3] = 1
    made = Appearance(plate=plate, plate_count=np.ones((4, 4), int), front=front)
    nothing = np.zeros((4, 4, 3), np.float32)
    layers = look.Layers(3 * plate * seen[..., None], seen, nothing, nothing, nothing, nothing)
    drawn = geom.srgb_to_linear(look.finish(layers, made, 0, haze=haze))[..., 0]
    np.testing.assert_allclose(drawn[1], [0.55, 0.0, 0.55, 0.25], atol=1e-3)
    np.testing.assert_allclose(drawn[0], [0.6, 0.6, 0.6, 0.2], atol=1e-3)


def test_a_floor_mirrors_only_where_it_shines():
    """Glass plates beside concrete: what the car takes away and adds in the mirror is seen on the plates alone."""
    plate, shine = np.full((4, 8, 3), 0.5, np.float32), np.zeros((4, 8), np.float32)
    shine[:, :4] = 1.0
    made = Appearance(plate=plate, plate_count=np.ones((4, 8), int), shine=shine)
    nothing, one = np.zeros((4, 8, 3), np.float32), np.ones((4, 8, 3), np.float32)
    now = look.Layers(nothing, np.zeros((4, 8), np.float32), one, one, 0.2 * one, 0.05 * one)
    np.testing.assert_allclose(look.behind(now, made)[0, [0, 7], 0], [0.35, 0.5], rtol=1e-5)


def test_light_from_below_a_glass_floor_knows_no_shadow():
    """The lamps of a pit stay where they are while a car passes over them; beside them the floor gets its shadow."""
    plate, own = np.full((4, 8, 3), 0.5, np.float32), np.zeros((4, 8), np.float32)
    own[:, :4], own[:, 4:6] = 1.0, 0.5
    made = Appearance(plate=plate, plate_count=np.ones((4, 8), int), own=own)
    nothing, one = np.zeros((4, 8, 3), np.float32), np.ones((4, 8, 3), np.float32)
    now = look.Layers(nothing, np.zeros((4, 8), np.float32), 0.2 * one, one, 0.1 * one, nothing)
    np.testing.assert_allclose(look.behind(now, made)[0, [0, 4, 7], 0], [0.5, 0.25 + 0.2 * 0.15, 0.2 * 0.4], rtol=1e-5)
    assert Appearance(plate=plate, plate_count=np.ones((4, 8), int), own=2 * own).check() == ["own is a share, 0 to 1"]
