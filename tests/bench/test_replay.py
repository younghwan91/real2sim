"""From the first samples of a recording to a start, a scene and a path: on events whose answer is known."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from made_up import DOWN, FRICTION, RESTITUTION, TILT, UP, ball, cube_on_board

from real2sim.bench import compare, replay, score
from real2sim.bench.data import FPS, Event, Take, mean
from real2sim.contract import geom, load_engine
from real2sim.contract.engine import Simulator


def test_when_it_begins_to_slide() -> None:
    t = np.arange(7) / FPS
    for release in (0.0, 0.02, 0.1):
        assert replay.slide(1.5 * np.maximum(t - release, 0)[:, None] ** 2 * DOWN) == pytest.approx(release, abs=5e-4)
    assert replay.slide(1.5 * (t[:, None] + 0.1) ** 2 * DOWN) == 0  # it slid already
    assert replay.slide(np.zeros((7, 3)) + [0, 0, 1e-5]) == 0  # nobody let go


def test_a_cube_is_laid_flat_on_its_board(tmp_path: Path) -> None:
    event = cube_on_board(tmp_path, askew=0.05)
    made = replay.rested(event, event.trials[0])
    assert np.degrees(geom.quat_angle(made.quat["cube"][0], TILT)) < 1e-3
    apart = (made.pos["cube"] - made.pos["board"]) @ UP
    assert apart == pytest.approx(0.035, abs=1e-6)
    assert made.pos["cube"] == pytest.approx(
        event.trials[0].pos["cube"]
    )  # what was measured is not moved, the board is


def test_when_and_where_a_ball_was_let_go(tmp_path: Path) -> None:
    event = ball(tmp_path)
    first = replay.fall(event, event.trials[0])
    assert first.t0 == pytest.approx(0.07, abs=1e-3)
    assert first.take.pos["ball"][0] == pytest.approx([0, 0, 0.3], abs=2e-4)
    assert np.abs(first.linvel).max() < 1e-3


def simulator(event: Event, take: Take, folder: Path) -> Simulator:
    scene = replay.scene(event, replay.measured(event, take), folder)
    return load_engine("mujoco", scene, compare.measured(event), threads=1)


@pytest.mark.parametrize("make", [cube_on_board, ball])
def test_the_simulated_path_is_the_recorded_one(make: Callable[[Path], Event], tmp_path: Path) -> None:
    """With the true friction and restitution, from nothing but the first samples: within 2 mm over half a second, except in the
    moment of the bounce, where the ball turns round within one step."""
    event = make(tmp_path)
    true = compare.contact(event, FRICTION, RESTITUTION if event.part is None else 0.0)
    for take in event.trials:
        made = compare.paths(event, simulator(event, take, tmp_path), [true])[0]
        off = np.linalg.norm(made - event.real(take), axis=1)
        assert np.median(off) < 2e-3 and off.max() < (2e-3 if event.part else 6e-3)


@pytest.mark.parametrize("make", [cube_on_board, ball])
def test_the_last_digit_stays_out_of_the_start(make: Callable[[Path], Event], tmp_path: Path) -> None:
    """It depends on the computer. Starts that differed in it gave paths that were up to 22 mm apart."""
    event = make(tmp_path)
    take = event.trials[0]
    other = Take(*({i: np.nextafter(x, 9) for i, x in table.items()} for table in (take.pos, take.quat)))
    a, b = (replay.scene(event, replay.measured(event, t), tmp_path) for t in (take, other))
    assert a.t0 == b.t0
    for table in ("pos0", "quat0", "linvel0", "angvel0"):
        for i, x in getattr(a, table).items():
            assert x.tobytes() == getattr(b, table)[i].tobytes()


def test_until_the_release_it_is_held(tmp_path: Path) -> None:
    event = cube_on_board(tmp_path, releases=(0.09,))
    true = compare.contact(event, FRICTION, 0.0)
    path = compare.paths(event, simulator(event, event.trials[0], tmp_path), [true])[0]
    assert score.rmse(path[:3], event.real(event.trials[0])[:3]) < 1e-4  # samples at 0, 33 and 67 ms


def test_the_fit_finds_the_friction(tmp_path: Path) -> None:
    event = cube_on_board(tmp_path)
    guess = compare.first_guess(event, tmp_path)
    assert guess.values["/pairs/board__cube:friction"].value == 0.3
    takes = [(simulator(event, take, tmp_path), event.real(take)) for take in event.trials]
    values, found = compare.fit(event, takes, guess)
    assert found["friction"] == pytest.approx(FRICTION, rel=0.02) and found["friction_sd"] < 0.01
    assert values["/pairs/board__cube:friction"] == found["friction"] and found["early_single_mm"] < 2


def test_the_mean_leaves_out_a_motor_that_turned_the_other_way() -> None:
    class Turntable:
        driven, part = True, "plate"

    t = np.arange(20) / FPS

    def take(speed: float) -> Take:
        return Take({"plate": np.zeros((20, 3))}, {"plate": geom.rotvec_to_quat(speed * t[:, None] * [0, 0, 1.0])})

    made = mean([take(-4.0), take(4.0), take(4.1), take(3.9)], Turntable())
    assert made.quat["plate"] == pytest.approx(take(4.0).quat["plate"], abs=1e-6)
