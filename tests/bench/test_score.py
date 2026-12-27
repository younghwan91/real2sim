"""The two numbers of GAUGE on paths whose distance is known, and on its own recordings against what its paper prints."""

import itertools

import numpy as np
import pytest

from real2sim.bench import data, score
from real2sim.bench.published import TABLE


def slow_dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Every monotonic path, tried one after the other."""
    best = (np.inf, 0.0)
    moves = [(1, 1), (1, 0), (0, 1)]
    for length in range(max(len(a), len(b)), len(a) + len(b)):
        for steps in itertools.product(moves, repeat=length - 1):
            cells = np.cumsum([(0, 0), *steps], 0)
            if tuple(cells[-1]) == (len(a) - 1, len(b) - 1) and cells.max(0).tolist() == [len(a) - 1, len(b) - 1]:
                total = np.linalg.norm(a[cells[:, 0]] - b[cells[:, 1]], axis=1).sum()
                best = min(best, (total, total / length))
    return best[1]


def test_known_distances() -> None:
    line = np.arange(10.0)[:, None] * [3.0, 4.0, 0.0]
    assert score.rmse(line, line) == score.dtw(line, line) == 0
    aside = line + [0, 0, 2.0]
    assert score.rmse(aside, line) == pytest.approx(2) and score.dtw(aside, line) == pytest.approx(2)
    late = np.concatenate([line[:1], line[:-1]])  # one sample behind: only the last step has no partner
    assert score.rmse(late, line) == pytest.approx(5 * np.sqrt(0.9))
    assert score.dtw(late, line) == pytest.approx(5 / 11)


def test_dtw_is_the_cheapest_path() -> None:
    rng = np.random.default_rng(0)
    for rows, columns in ((4, 4), (3, 5), (5, 3)):
        a, b = rng.normal(size=(rows, 2)), rng.normal(size=(columns, 2))
        assert score.dtw(a, b) == pytest.approx(slow_dtw(a, b))
    many = rng.normal(size=(6, 12, 3))
    assert score.dtw(many, many[0]) == pytest.approx([float(score.dtw(m, many[0])) for m in many])


@pytest.mark.parametrize("name", TABLE)
def test_the_spreads_of_the_paper(name: str, tmp_path) -> None:
    """All 27 rows of its table 6, from its recordings, to the last digit it prints."""
    if not data.CLIPS.is_dir() or not list(data.CLIPS.glob("gauge-*")):
        pytest.skip("data/clips/gauge-* is not here")
    event, row = data.load(name, tmp_path), TABLE[name]
    got = score.spread(np.stack([event.real(take) for take in event.trials]) * 1e3)
    printed = (row.rmse_spread, row.rmse_sd, row.dtw_spread, row.dtw_sd)
    assert (got.rmse, got.rmse_sd, got.dtw, got.dtw_sd) == pytest.approx(printed, abs=0.00501)
