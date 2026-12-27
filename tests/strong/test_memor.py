import numpy as np

from real2sim.strong.memor.model import to_picture


def test_the_middle_of_its_small_picture_is_the_middle_of_ours() -> None:
    """512 x 288 px, the first pixel's centre at 0: the middle is (255.5, 143.5). Ours has 1280 x 720, the middle at (640, 360)."""
    K = np.array([[400.0, 0, 255.5], [0, 410.0, 143.5], [0, 0, 1]])
    np.testing.assert_allclose(to_picture(K, (2.5, 2.5)), [[1000, 0, 640], [0, 1025, 360], [0, 0, 1]])
