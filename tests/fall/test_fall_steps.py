"""The clock of a run and the flight before the first touch. The loop itself needs the engine's container."""

import dataclasses

import numpy as np
import pytest

from real2sim.fall import steps


def test_steps_are_fine_first_and_coarse_later():
    clock = steps.times(3.0, [[3.5, 1 / 240], [5.0, 1 / 60]])
    d = np.diff(clock)
    assert (len(clock), clock[0], clock[-1]) == (1 + 120 + 90, 3.0, pytest.approx(5.0))
    np.testing.assert_allclose(d[:120], 1 / 240)
    np.testing.assert_allclose(d[120:], 1 / 60)


def test_a_phase_that_is_over_before_it_begins_is_without_steps():
    clock = steps.times(3.0, [[3.2, 1 / 480], [3.2, 1 / 240], [3.2, 1 / 60]])  # what a run with half the steps is given
    assert (len(clock), clock[-1]) == (1 + 96, pytest.approx(3.2))


def test_a_step_damps_by_itself_and_that_is_taken_off():
    assert steps.lossy(0.47, 1 / 960) == pytest.approx(0.47 - 2 / 960 / 0.008)
    assert steps.lossy(0.47, 1 / 480) == 0


def test_flying_on_is_a_parabola_and_an_even_turn(scene):
    moving = dataclasses.replace(
        scene, linvel0={"ball": np.array([0.1, 0, -1.0])}, angvel0={"ball": np.array([0, 0, 2.0])}
    )
    later = steps.flown(moving, scene.t0 + 0.05)
    np.testing.assert_allclose(later.pos0["ball"], [0.005, 0, 0.4 - 0.05 - 9.81 * 0.05**2 / 2])
    np.testing.assert_allclose(later.linvel0["ball"], [0.1, 0, -1.0 - 9.81 * 0.05])
    assert 2 * np.arcsin(later.quat0["ball"][3]) == pytest.approx(0.1)
    assert (later.t0, later.t0 + later.duration) == (scene.t0 + 0.05, pytest.approx(scene.t0 + scene.duration))
    twice = steps.flown(steps.flown(moving, scene.t0 + 0.02), scene.t0 + 0.05)
    np.testing.assert_allclose(twice.pos0["ball"], later.pos0["ball"])
