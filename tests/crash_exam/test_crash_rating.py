"""The rating of ISO/TS 18571: against numbers of a published implementation, and what it has to say about simple curves."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.crash.exam.rating import rate

T = np.arange(0, 0.1, 1e-4)
PULSE = -40 * 9.81 * np.sin(np.pi * T / 0.08).clip(0) ** 2 * (T < 0.08)
WAVY = PULSE + 30 * np.sin(2 * np.pi * 60 * T)
speed = lambda pulse: 15.6 + np.cumsum(pulse) * 1e-4
# corridor, phase, magnitude, slope and sum by objective-rating-metrics 1.3 (TU Graz, MIT)
PUBLISHED = {
    "3 ms late, a tenth higher": (PULSE, 1.1 * np.interp(T - 0.003, T, PULSE), (0.8497, 0.8500, 0.9605, 0.9500, 0.8920)),
    "a wave on top": (PULSE, WAVY, (0.9587, 1.0000, 0.9458, 0.5435, 0.8813)),
    "their speeds": (speed(PULSE), speed(WAVY), (1.0000, 1.0000, 0.9944, 0.9395, 0.9868)),
    "7 ms early, a fifth lower": (PULSE, 0.8 * np.interp(T + 0.007, T, PULSE), (0.6424, 0.6500, 0.8721, 0.9000, 0.7414)),
}  # fmt: skip


@pytest.mark.parametrize("name", PUBLISHED)
def test_it_gives_the_numbers_of_the_published_implementation(name: str) -> None:
    reference, curve, said = PUBLISHED[name]
    its = rate(reference, curve)
    assert (its.corridor, its.phase, its.magnitude, its.slope, its.total) == pytest.approx(said, abs=1.5e-4)


def test_a_curve_is_excellent_beside_itself_and_poor_beside_nothing() -> None:
    assert rate(PULSE, PULSE).total == pytest.approx(1) and rate(PULSE, PULSE).grade == "excellent"
    assert rate(PULSE, 0 * PULSE).grade == "poor"


def test_the_shift_says_which_curve_is_late() -> None:
    assert rate(PULSE, np.interp(T - 0.004, T, PULSE)).shift_s == pytest.approx(0.004)
    assert rate(PULSE, np.interp(T + 0.004, T, PULSE)).shift_s == pytest.approx(-0.004)


def test_what_cannot_be_compared_is_no_zero() -> None:
    with pytest.raises(ValueError, match="same samples"):
        rate(PULSE, PULSE[:-1])
    with pytest.raises(ValueError, match="never changes"):
        rate(np.ones(100), np.zeros(100))
