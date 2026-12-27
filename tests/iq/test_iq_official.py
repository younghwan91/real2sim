"""The benchmark's own code in its container: `uv run pytest -q -m modal tests/iq`, a tenth of a cent."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from iq_toys import SIDE, SPREAD

from real2sim.contract import Report
from real2sim.core import runner
from real2sim.core.recipe import load
from real2sim.core.store import Store


@pytest.mark.modal
def test_films_with_known_scores(tmp_path: Path) -> None:
    (tmp_path / "square.toml").write_text('[steps.square]\nuse = "toy_iq.square"\n')
    folder = tmp_path / "run"
    record = runner.run(load(tmp_path / "square.toml"), Store(tmp_path / "store"), folder, say=print)
    assert record["status"] == "done", (folder / "logs" / "square.log").read_text()
    got = Report.load(folder / "artifacts" / "square.report").metrics

    parts = ("spatial", "spatiotemporal", "weighted_spatial", "mse")
    assert [got[f"same/{part}"] for part in parts] == [1, 1, 1, 1] and got["same/score"] == 1

    def overlap(lower: int) -> float:
        return (SIDE - lower) / (SIDE + lower)

    # Twice as far from take 1 as take 2 is: the overlap over that of the takes, and half as good in the colours.
    for part in parts[:3]:
        assert got[f"lower/{part}"] == pytest.approx(overlap(2 * SPREAD) / overlap(SPREAD), abs=0.02), part
    assert got["lower/mse"] == pytest.approx(0.5, abs=0.02)

    # Nothing moves: no overlap but in the first frame, which has none in any film.
    assert got["still/spatial"] == got["still/weighted_spatial"] == 0 and got["still/spatiotemporal"] < 0.02
    assert got["still/mse"] == pytest.approx(SPREAD / SIDE, abs=0.02)

    # A view has the same score alone as beside the others, and a film the same alone as after another one.
    assert [got[f"three/{view}"] for view in ("left", "center", "right")] == [
        got[f"{kind}/score"] for kind in ("still", "lower", "same")
    ]
    assert got["alone/score"] == got["lower/score"]
