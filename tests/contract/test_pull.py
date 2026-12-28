"""What one rope carries, read off the film."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import ArtifactError, Pull


def some(**change: object) -> Pull:
    read = Pull(
        rope="strap",
        body="weight",
        free=(84, 88),
        stretch=(1.34, 0.07),
        length=(0.66, 0.05),
        frames=np.array([[89, 94], [95, 100], [103, 110]]),
        share=np.array([0.98, 0.9, 0.7]),
        lift=np.array([0.0, 0.02, -0.01]),
        sigma=np.array([0.02, 0.02, 0.01]),
        factor=0.2,
        shift=0.01,
        lag=0.1,
    )
    return replace(read, **change)


def test_a_pull_comes_back_as_it_was_saved(tmp_path) -> None:
    again = Pull.load(some().save(tmp_path / "pull"))
    for name in ("rope", "body", "free", "stretch", "length", "factor", "shift", "lag"):
        assert getattr(again, name) == getattr(some(), name), name
    for name in ("frames", "share", "lift", "sigma"):
        np.testing.assert_array_equal(getattr(again, name), getattr(some(), name))


def test_what_the_rope_does_not_carry_something_else_does() -> None:
    """And more than the weight while the body is slowed down."""
    np.testing.assert_allclose(some().rest, [0.02, 0.12, 0.29])


def test_what_all_readings_share_is_in_the_whole_sigma() -> None:
    alone, shared = some(factor=0.0, shift=0.0), some()
    np.testing.assert_allclose(alone.whole_sigma, alone.sigma)
    np.testing.assert_allclose(shared.whole_sigma[-1], np.sqrt(0.01**2 + 0.01**2 + (0.2 * 0.3) ** 2))


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"rope": "Strap"}, "bad object id 'Strap'"),
        ({"body": "strap"}, "appears twice"),
        ({"free": (88, 84)}, "free must be a first and a last frame"),
        ({"free": (84, 89)}, "readings must come one after the other, after the free frames"),
        ({"stretch": (1.0, 0.1)}, "no band under a load is .* 1.0 times"),
        ({"stretch": (1.3, -0.1)}, "no sigma and no lag is below 0"),
        ({"length": (0.0, 0.1)}, "no band under a load is 0.0 m long"),
        ({"frames": np.array([[89, 95], [95, 100], [103, 110]])}, "one after the other"),
        ({"frames": np.array([[89, 94], [100, 95], [103, 110]])}, "one after the other"),
        ({"frames": np.array([[89.0, 94], [95, 100], [103, 110]])}, "clip frame numbers"),
        ({"frames": np.empty((0, 2), int)}, "at least one reading"),
        ({"share": np.array([0.9, 0.8])}, "share has shape"),
        ({"lift": np.array([0.0, np.nan, 0.0])}, "lift is not finite"),
        ({"sigma": np.array([0.02, 0.0, 0.01])}, "sigma must be positive"),
        ({"shift": -0.01}, "no sigma and no lag is below 0"),
    ],
)
def test_what_a_reader_could_misread_is_refused(tmp_path, change: dict, said: str) -> None:
    with pytest.raises(ArtifactError, match=said):
        some(**change).save(tmp_path)
