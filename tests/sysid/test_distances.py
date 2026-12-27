"""Named distances: what one sigma, a gap in the video and a run that blew up count."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import Refused
from real2sim.sysid.distances import FAR, Distance, Distances

DEPTH, POINTS = np.linspace(0, 0.1, 50), np.zeros((20, 30, 2))


def seen(depth: np.ndarray = DEPTH) -> Distances:
    return Distances({
        "depth": Distance(lambda run: run["depth"], depth, 0.01),
        "points": Distance(lambda run: run["points"], POINTS, 2.0),
    })  # fmt: skip


def run(deeper: float = 0.0, right: float = 0.0) -> dict[str, np.ndarray]:
    return {"depth": DEPTH + deeper, "points": POINTS + [right, 0]}


def test_one_sigma_everywhere_is_a_loss_of_one():
    distances = seen()
    loss = (distances.residuals([run(), run(0.01), run(0.01, np.sqrt(8))]) ** 2).sum(1)
    assert loss[0] == 0 and abs(loss[1] - 0.5) < 0.02 and abs(loss[2] - 1) < 0.04  # the few per cent: `ROBUST`
    assert distances.table([run(0.01)]) == {"depth": 0.01, "points": 0.0}
    assert distances.misses([run(-0.01)])["depth"] == [-0.01] * 8
    assert distances.size == 50 + 20 * 30 * 2 and distances.parts["points"].sum() == 1200


def test_what_the_video_does_not_say_does_not_count():
    gap = DEPTH.copy()
    gap[:25] = np.nan
    r = seen(gap).residuals([run(0.01)])
    assert r.shape == (1, 25 + 1200) and abs((r**2).sum() - 0.5) < 0.02
    assert seen(gap).misses([run(0.01)], windows=5)["depth"][0] is None
    with pytest.raises(Refused, match="not_measured: depth"):
        seen(np.full(50, np.nan))


def test_a_run_that_does_not_get_there_is_far_off():
    short = run()
    short["depth"] = np.where(np.arange(50) < 40, short["depth"], np.nan)
    distances = seen()
    fine, stopped, dead = (distances.residuals([run(), short, None]) ** 2).sum(1)
    assert fine == 0 and stopped > 10 and dead > 2 * stopped
    assert distances.table([None]) == {"depth": FAR * 0.01, "points": FAR * 2.0}
    with pytest.raises(ValueError, match="depth: a run shows"):
        distances.residuals([run() | {"depth": DEPTH[:10]}])
