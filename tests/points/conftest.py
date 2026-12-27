from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from points_truth import Film


@pytest.fixture(scope="session")
def soft() -> Film:
    """A sheet and a ball that bend, a card that does not, and where every place of them is."""
    return Film(seed=0)


@pytest.fixture(scope="session")
def soft_inputs(soft: Film, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return soft.save(tmp_path_factory.mktemp("soft"))
