"""Runs foretold from runs, and draws that find known numbers. No engine: a run is a formula."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.sysid.emulator import Emulator
from real2sim.sysid.temper import tempered

DEPTH = np.linspace(0.02, 0.1, 9)


def pressed(x: np.ndarray) -> np.ndarray:
    """(runs, 9) ln of a force over depth: ln stiffness, how it stiffens, and a number that nothing depends on."""
    return x[:, :1] + (1.5 + x[:, 1:2]) * np.log(DEPTH / 0.05) + 0.3 * np.sin(2 * x[:, :1]) * DEPTH / 0.1


def drawn(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform([-1, 0, -1], [1, 1, 1], (n, 3))


def test_a_run_is_foretold_from_others() -> None:
    rng = np.random.default_rng(0)
    x, new = drawn(rng, 120), drawn(rng, 60)
    foretell = Emulator(x, pressed(x))
    off = np.sqrt(((foretell(new) - pressed(new)) ** 2).mean())
    assert off < 0.02 * pressed(new).std()
    assert off / 2.5 < np.sqrt(np.diag(foretell.error).mean()) < 2.5 * off + 0.02


def test_its_error_is_measured_where_the_runs_have_a_kink() -> None:
    rng = np.random.default_rng(1)

    def kinked(x: np.ndarray) -> np.ndarray:
        return pressed(x) + np.where(x[:, 2:] > 0.2, 1.0, 0.0)

    x, new = drawn(rng, 120), drawn(rng, 200)
    foretell = Emulator(x, kinked(x))
    off = np.sqrt(((foretell(new) - kinked(new)) ** 2).mean())
    said = np.sqrt(np.diag(foretell.error).mean())
    assert off > 0.05 and 0.7 < said / off < 1.8  # rather too large: each is foretold from seven eighths of the runs


def test_draws_and_evidence_of_a_known_answer() -> None:
    rng, sigma = np.random.default_rng(2), 0.1  # first guess N(0, 1) in two numbers, one of them measured as 0.8 +- 0.1

    def prior(x: np.ndarray) -> np.ndarray:
        return -0.5 * (x**2).sum(1)

    def says(x: np.ndarray) -> np.ndarray:
        return -0.5 * ((x[:, 0] - 0.8) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))

    x, evidence = tempered(rng, lambda n: rng.standard_normal((n, 2)), prior, says)
    share = 1 / (1 + sigma**2)
    assert x[:, 0].mean() == pytest.approx(0.8 * share, abs=0.02) and x[:, 0].std() == pytest.approx(0.0995, abs=0.015)
    assert abs(x[:, 1].mean()) < 0.12 and x[:, 1].std() == pytest.approx(1, abs=0.12)
    true = -0.5 * 0.8**2 * share - 0.5 * np.log(2 * np.pi * (1 + sigma**2))
    assert evidence == pytest.approx(true, abs=0.15)


def test_nothing_is_drawn_where_it_cannot_be() -> None:
    rng = np.random.default_rng(3)

    def prior(x: np.ndarray) -> np.ndarray:
        return np.where(((x >= 0) & (x <= 1)).all(1), 0.0, -np.inf)

    x, _ = tempered(rng, lambda n: rng.random((n, 1)), prior, lambda x: 40 * x[:, 0])
    assert x.min() >= 0 and x.max() <= 1 and np.median(x) > 0.95


def test_the_ranges_hold_the_truth_as_often_as_they_say() -> None:
    """Twenty runs with known numbers play the video, each read with one factor of 20 % that nobody knows. As an unknown of its
    own that factor does no harm; put into the noise around what was measured, it would pull the answer."""
    rng = np.random.default_rng(4)
    x, truth = drawn(rng, 120), drawn(rng, 20)
    foretell, low, high = Emulator(x, pressed(x)), np.array([-1.0, 0, -1]), np.ones(3)
    own, inside = foretell.error, 0
    root = np.linalg.cholesky(own + 0.03**2 * np.eye(len(DEPTH)))

    def draw(n: int) -> np.ndarray:
        return np.c_[drawn(rng, n), rng.normal(0, 0.2, n)]

    def prior(x: np.ndarray) -> np.ndarray:
        there = ((x[:, :3] >= low) & (x[:, :3] <= high)).all(1)
        return np.where(there, -0.5 * (x[:, 3] / 0.2) ** 2, -np.inf)

    for t in truth:
        video = pressed(t[None])[0] + rng.normal(0, 0.2) + rng.normal(0, 0.03, len(DEPTH))

        def says(x: np.ndarray, video: np.ndarray = video) -> np.ndarray:
            off = foretell(x[:, :3]) + x[:, 3:] - video
            return -0.5 * (np.linalg.solve(root, off.T) ** 2).sum(0)

        found, _ = tempered(rng, draw, prior, says, 600)
        a, b = np.quantile(found[:, :3], [0.025, 0.975], axis=0)
        inside += ((a <= t) & (t <= b)).astype(int)
    assert (inside >= 17).all(), inside
