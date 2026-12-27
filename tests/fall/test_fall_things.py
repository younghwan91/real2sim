"""The cover of a pillow on which something will fall."""

import numpy as np
import pytest

from real2sim.fall import things


def test_grid_lines_are_close_where_something_lands():
    lines = things.graded(0.66, 0.05) * 0.33
    step, middle = np.diff(lines), (lines[1:] + lines[:-1]) / 2
    assert (lines[0], lines[-1]) == (pytest.approx(-0.33), pytest.approx(0.33))
    np.testing.assert_allclose(step[np.abs(middle - 0.05) < 0.04], things.FINE, rtol=0.05)
    np.testing.assert_allclose(step[np.abs(middle - 0.05) > 0.17], things.WIDE, rtol=0.05)
    assert np.abs(np.diff(np.log(step))).max() < 0.25  # no jumps
