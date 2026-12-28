from __future__ import annotations

import pytest
import small

from real2sim.contract import Assets, Rollout


@pytest.fixture(scope="session")
def scene(tmp_path_factory: pytest.TempPathFactory) -> tuple[Assets, Rollout]:
    """See `small`. Whoever changes something makes a copy."""
    return small.scene(tmp_path_factory.mktemp("small"))
