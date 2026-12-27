import numpy as np

from real2sim.points import choose


def test_places_lie_where_the_print_holds_and_most_near_the_outline(soft, soft_inputs):
    mask, frame = soft.masks["sheet"][0], soft.frames[0]
    blurred = choose.blur(frame, mask, 1.5)
    found, plain = choose.places(blurred, mask, 100, 0.05)
    rows, cols = np.nonzero(mask)
    right, low = np.ptp(cols) * 0.8 + cols.min(), np.ptp(rows) * 0.8 + rows.min()  # the corner without a print
    assert len(found) > 150 and len(plain) > 5
    assert not ((found > (right, low)).all(1)).any()
    assert (plain > (right - 30, low - 25)).all(1).mean() > 0.8
    apart = np.linalg.norm(found[:, None] - found[None], axis=-1) + 99 * np.eye(len(found))
    step = np.sqrt(mask.sum() / 100)
    assert step / 2 <= apart.min() and apart.min(1).max() < 2 * step


def test_an_edge_and_a_slope_of_light_hold_nothing():
    x = np.arange(80.0) * np.ones((80, 1))
    everywhere = np.ones((80, 80), bool)
    for look in (100 + 2 * x, np.where(x < 40, 50, 200)):
        assert choose.blur(np.repeat(look[..., None], 3, 2).astype(np.uint8), everywhere, 1.0)[20:60, 20:60].min() > 1
    corner = np.where((x < 40) & (x.T < 40), 50, 200)
    assert choose.blur(np.repeat(corner[..., None], 3, 2).astype(np.uint8), everywhere, 1.0)[40, 40] < 0.05


def test_a_thing_is_chosen_from_its_first_calm_frame():
    rng = np.random.default_rng(0)
    print_ = rng.integers(0, 255, (40, 60, 3), np.uint8)
    frames = np.stack([np.roll(print_, 3 * min(f, 4), 1) for f in range(10)])  # it stops at frame 4
    late = np.zeros((10, 40, 60), bool)
    late[6:, 10:30, 10:50] = True  # and this one comes later
    early = np.ones((10, 40, 60), bool)
    assert choose.still(frames, [early]) == [5]
    assert choose.still(frames, [late, early]) == [6, 6]


def test_noise_is_read_from_pictures_that_differ():
    rng = np.random.default_rng(0)
    frames = np.clip(np.round(120 + rng.normal(0, 2, (12, 90, 90, 3))), 0, 255).astype(np.uint8)
    frames[:8] = frames[0]  # copies
    assert abs(choose.noise(frames) - 2) < 0.4
