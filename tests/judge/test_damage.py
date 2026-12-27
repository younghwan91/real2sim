import cv2
import numpy as np
import pytest
from two_takes import picture

from real2sim.judge.damage import DAMAGES, damage
from real2sim.judge.protocol import LEVELS

FRAME, THINGS = picture(8, 0)  # the block covers columns 44-63, rows 34-63; its shadow rows 62-69
FAR = np.s_[:20, 100:]


def damaged(name: str, frame: np.ndarray, things: np.ndarray) -> np.ndarray:
    return damage(name, frame, things, LEVELS[name])


def changed(name: str) -> np.ndarray:
    return np.abs(damaged(name, FRAME, THINGS).astype(int) - FRAME).max(-1)


@pytest.mark.parametrize("name", DAMAGES)
def test_a_damage_is_small_but_there(name: str) -> None:
    assert changed(name).max() >= 3 and changed(name).mean() < 16


@pytest.mark.parametrize("name", ["sharpened", "smoothed", "weak_shadows", "floating"])
def test_far_from_the_blocks_nothing_changes(name: str) -> None:
    assert changed(name)[FAR].max() == 0


def test_sharpened_blocks_have_halos_on_both_sides_of_their_edge() -> None:
    block = np.arange(160)[None, :] >= 80
    step = np.where(block[..., None], 160, 80).astype(np.uint8) * np.ones((96, 1, 3), np.uint8)
    after = damaged("sharpened", step, np.repeat(block, 96, 0)).astype(int)[48, :, 0]
    # A blur of 1.2 px takes 34 % of the step from the first pixel beside an edge.
    halo = min(LEVELS["sharpened"] * 80 * 0.34, 80)
    assert after.max() - 160 == pytest.approx(halo, abs=4) and 80 - after.min() == pytest.approx(halo, abs=4)
    assert np.array_equal(after[:74], step[48, :74, 0])


def test_the_saturation_has_the_strength_of_the_protocol() -> None:
    before, after = (
        cv2.cvtColor(f, cv2.COLOR_RGB2HSV)[..., 1].mean() for f in (FRAME, damaged("saturated", FRAME, THINGS))
    )
    assert after / before == pytest.approx(LEVELS["saturated"], abs=0.03)


def test_smoothing_takes_the_texture_and_leaves_the_colour() -> None:
    inside = np.s_[40:58, 48:60]
    after = damaged("smoothed", FRAME, THINGS)
    assert after[inside].std(axis=(0, 1)).max() < 0.4 * FRAME[inside].std(axis=(0, 1)).max()
    assert np.abs(after[inside].mean((0, 1)) - FRAME[inside].mean((0, 1))).max() < 1.5


def test_a_floating_block_is_three_pixels_higher_and_its_shadow_is_not() -> None:
    after = damaged("floating", FRAME, THINGS)
    assert np.abs(after[36:57, 48:60].astype(int) - FRAME[39:60, 48:60]).max() <= 1
    assert np.array_equal(after[66:, 40:70], FRAME[66:, 40:70])


def test_a_weak_shadow_is_gone_and_leaves_no_line_along_the_block() -> None:
    table = np.full((288, 480, 3), 140, np.uint8)
    things = np.zeros((288, 480), bool)
    things[80:160, 200:240] = True
    table[150:180, 190:250] = 84  # 40 % darker
    table[things] = (190, 50, 40)
    after = damaged("weak_shadows", table, things)
    assert after[168:172, 210:230].mean() > 84 + 0.8 * 56
    assert np.array_equal(after[things], table[things])
    # Judges named the line and not the shadow as long as the light began with a jump at the edge of the mask.
    gain = after[160:172, 220].mean(-1) / table[160:172, 220].mean(-1)
    assert gain[0] < 1.1 and np.diff(gain).max() < 0.25
