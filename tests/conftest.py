"""Synthetic clips with their whole truth, for the tests of every area.

    def test_mine(truth_domino, tmp_path):
        inputs = {name: truth_domino.dir(name) for name in ("clip", "camera")}
        call(my_module, inputs, tmp_path)
        assert ... truth_domino.load("poses") ...

The first test that asks for a clip makes it (seconds). Then it stays for all copies of the project on this computer, so
tests must not write into it.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from real2sim.contract import CameraProfile
from real2sim.synth.cache import cached
from real2sim.synth.truth import Truth

SMALL = (384, 216)


@pytest.fixture(scope="session")
def synth() -> Callable[..., Truth]:
    """synth("domino", seed=3, size=(1280, 720)): any clip, by the arguments of `real2sim.synth.generate.make`."""
    return cached


@pytest.fixture(scope="session")
def truth_domino(synth: Callable[..., Truth]) -> Truth:
    """Six blocks and the stick, like the first real clip: 15 ms exposure, 30 ms rolling shutter, noise; held-out views
    `left` and `right`."""
    return synth("domino", size=SMALL)


@pytest.fixture(scope="session")
def truth_domino_take2(synth: Callable[..., Truth]) -> Truth:
    """The same blocks and params filmed again, held out: other start places, turns and stick time. Main view only."""
    return synth("domino", take=1, size=SMALL, views=())


@pytest.fixture(scope="session")
def truth_domino_simple(synth: Callable[..., Truth]) -> Truth:
    """The first take without rolling shutter, motion blur, vignette and noise. Main view only."""
    return synth("domino", size=SMALL, views=(), camera=CameraProfile())


@pytest.fixture(scope="session")
def truth_slide_bounce(synth: Callable[..., Truth]) -> Truth:
    """A box slides to rest and a ball bounces: friction and restitution can be read from the motion. Held-out view
    `right`."""
    return synth("slide_bounce", size=SMALL, views=("right",))


@pytest.fixture(scope="session")
def truth_stack_push(synth: Callable[..., Truth]) -> Truth:
    """A driver pushes and turns a textured bracket of three convex pieces that carries a can. Held-out view `right`."""
    return synth("stack_push", size=SMALL, views=("right",))


@pytest.fixture(scope="session")
def truth_pillow(synth: Callable[..., Truth]) -> Truth:
    """A hand lets a weight down on a pillow on a rubber band, 2.5 s: soft nodes, and `tracks` on the cloth. It hangs still until
    frame 3, comes down evenly from frame 18 on and touches in frame 32. 11 ms exposure, all rows at once. Main view only."""
    from real2sim.synth.bending import RUN

    if not RUN.exists():
        pytest.skip("uv run python scripts/dev/fetch_clip.py mock-pillow")
    camera = CameraProfile(vignette=[-0.10, -0.05, 0.0], shutter_s=0.011, noise=[1.5e-4, 2e-6])
    return synth("pillow", size=SMALL, frames=75, views=(), camera=camera)
