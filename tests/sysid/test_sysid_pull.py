"""What a rope is seen to carry, handed to the first guesses and to the fit of what lies under its thing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Params, Pull, Quantity, call
from real2sim.sysid import modules
from real2sim.sysid import soft as fitting


@pytest.fixture
def pull() -> Pull:
    frames = np.array([[33, 38], [39, 44], [45, 50]])
    share, lift = np.array([0.95, 0.8, 0.6]), np.array([0.0, 0.01, 0.0])
    return Pull("strap", "kettlebell", (20, 32), (1.3, 0.1), (0.7, 0.05), frames, share, lift, np.array([0.02, 0.02, 0.03]),
                factor=0.2, shift=0.02, lag=0.1)  # fmt: skip


def inputs(truth, pull: Pull, folder: Path, *names: str) -> dict[str, Path]:
    return {name: truth.dir(name) for name in names} | {"pull": pull.save(folder / "pull")}


def test_the_hand_stops_at_what_the_rope_carries_in_the_end(truth_pillow, pull: Pull, tmp_path) -> None:
    given = inputs(truth_pillow, pull, tmp_path, "masks", "assets")
    objects = [{"id": "kettlebell", "mass_kg": 13.6}]
    job = call(modules.priors, given, tmp_path / "out", {"materials": {"support": "wood"}, "objects": objects})
    hand = Params.load(job.outputs["params"]).values["/ropes/strap:let_go"]
    assert (hand.value, hand.provenance) == (0.6, "measured") and "frames 45 to 50" in hand.source
    assert hand.sigma == pytest.approx(np.sqrt(0.03**2 + 0.02**2 + (0.2 * 0.4) ** 2))


def test_the_fit_reads_the_rope_as_a_scale(truth_pillow, pull: Pull, tmp_path, monkeypatch) -> None:
    """In newtons by the mass of the thing, and nothing of a reading that ends after the last frame that it may look at."""
    told = {}

    def fit(*parts, **params) -> Params:
        told.update(params)
        assert len(parts) == 7
        return Params({"/objects/pillow:density": Quantity(20.0, "kg/m^3", 1.0, 1.0, 50.0, "default", "nobody")})

    monkeypatch.setattr(fitting, "fit", fit)
    given = inputs(truth_pillow, pull, tmp_path, "scene", "params", "poses", "tracks", "masks", "camera", "assets")
    call(modules.soft, given, tmp_path / "out", {"touch": 32.0, "last": 47})
    weight = 13.6 * 9.81
    assert [row[:2] for row in told["scale"]] == [[33, 38], [39, 44]]
    np.testing.assert_allclose([row[2] for row in told["scale"]], weight * np.array([0.05, 0.21]), rtol=1e-3)
    shared = max((0.02 * weight) ** 2 - fitting.SHIFT**2, 0)  # what the fit's own shift does not hold
    np.testing.assert_allclose([row[3] for row in told["scale"]], np.hypot(0.02 * weight, shared**0.5), rtol=1e-3)
    assert told["lag"] == pytest.approx(0.1 * weight, rel=1e-3)
    parts = [truth_pillow.load(name) for name in ("poses", "tracks", "masks", "camera", "assets")]
    look, video = fitting.watched(*parts, "kettlebell", "pillow", told["scale"], 32.0, 47)
    np.testing.assert_allclose(video.force, [row[2] for row in told["scale"]])
    assert look.rows.tolist() == [[33, 38], [39, 44]]
