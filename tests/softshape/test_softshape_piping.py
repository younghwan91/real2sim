import cv2
import numpy as np
from scipy.spatial import cKDTree

from real2sim.softshape import piping


def test_a_cord_is_followed_to_a_fraction_of_a_pixel():
    rng = np.random.default_rng(1)
    x = np.linspace(40, 1160, 4000)
    line = np.stack([x, 200 + 25 * np.sin(x / 90) + 0.05 * x], 1)
    picture = np.full((420, 1200), 150.0, np.float32)
    picture[np.indices(picture.shape)[0] > 200 + 0.05 * np.arange(1200)] *= 0.6  # the lower panel lies in shadow
    picture = cv2.GaussianBlur(picture, (0, 0), 9)
    drawn = np.zeros_like(picture)
    cv2.polylines(drawn, [np.round((line - 0.5) * 16).astype(int)], False, 1.0, 15, cv2.LINE_AA, 4)
    picture = np.where(drawn > 0.5, 18, picture) + rng.normal(0, 4, picture.shape)
    picture = np.repeat(np.clip(cv2.GaussianBlur(picture, (0, 0), 1.2), 0, 255).astype(np.uint8)[..., None], 3, 2)
    ends = [(line[k] + rng.normal(0, 4, 2)).tolist() for k in range(0, 4000, 500)] + [line[-1].tolist()]
    ends[0] = line[0].tolist()
    found = piping.follow(picture, ends, 15.0, reach=22)
    off = cKDTree(line).query(found)[0]
    assert np.median(off) < 0.6 and np.quantile(off, 0.95) < 1.8  # of a cord 15 px wide
    assert np.linalg.norm(found[-1] - line[-1]) < 1.0
