"""The script that completes the first courses adds two words and touches nothing else."""

import importlib.util
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Course

FILE = Path(__file__).resolve().parents[2] / "scripts/research/courant_settings.py"
if not FILE.exists():
    pytest.skip("this copy has no scripts", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("courant_settings", FILE)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


@pytest.mark.parametrize(
    ("run", "said", "added"),
    [("52261035395", {"ranks": 4}, {"reading", "contact"}), ("52243040640", {"reading": "as LS-DYNA"}, {"contact"})],
)
def test_it_adds_what_is_missing_and_leaves_the_rest(tmp_path, run, said, added):
    places, way = np.arange(6, dtype=np.float32).reshape(2, 3), np.zeros((2, 2, 3), np.int16)
    way[1] = 7
    Course(
        t=np.array([0.0, 0.01]), x0=places, move=way, strain=np.array([[3], [5]], np.uint8), t_strain=np.array([0.0, 0.01]),
        gone=np.array([0.01], np.float32), engine="opencourant@1", settings=said, origin="so far",
    ).save(tmp_path)  # fmt: skip
    before = Course.load(tmp_path)
    script.main(str(tmp_path), run)
    after = Course.load(tmp_path)
    assert set(after.settings) - set(said) == added and after.settings | said == after.settings
    for name in (field.name for field in fields(Course) if field.name != "settings"):
        np.testing.assert_equal(getattr(after, name), getattr(before, name), name)
