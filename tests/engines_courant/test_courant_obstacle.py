"""The surface of a pole and of a block that the car can run into."""

import numpy as np

from real2sim.engines.courant import obstacle


def outward(places: np.ndarray, corners: np.ndarray) -> np.ndarray:
    a, b, c, d = (places[corners[:, k]] for k in range(4))
    normal = np.cross(c - a, d - b)
    return normal / np.linalg.norm(normal, axis=1)[:, None]


def test_a_pole_is_round_and_stands_a_radius_behind_its_front():
    places, corners = obstacle.pole(0.254, 1.5)
    np.testing.assert_allclose(np.linalg.norm(places[:, :2] - [0.127, 0], axis=1).max(), 0.127, atol=1e-9)
    assert places[:, 0].min() == 0 and places[:, 2].min() == 0 and places[:, 2].max() == 1.5
    side = np.abs(outward(places, corners)[:, 2]) < 0.5
    middle = places[corners].mean(1) - [0.127, 0, 0]
    assert ((outward(places, corners) * middle)[side, :2].sum(1) > 0).all()  # seen from outside
    chord = 0.127 - np.linalg.norm(middle[side, :2], axis=1)
    assert chord.max() < 2e-4  # m that a flat piece cuts off


def test_a_block_has_a_front_two_sides_and_a_top_without_gaps():
    places, corners = obstacle.block(1.0, 0.8, 0.65)
    np.testing.assert_allclose([places.min(0), places.max(0)], [[0, -0.4, 0], [1.0, 0.4, 0.65]], atol=1e-12)
    normal = np.rint(outward(places, corners))
    area = {tuple(int(x) for x in n): 0.0 for n in np.unique(normal, axis=0)}
    a, b, c, d = (places[corners[:, k]] for k in range(4))
    for n, size in zip(normal, np.linalg.norm(np.cross(c - a, d - b), axis=1) / 2):
        area[tuple(int(x) for x in n)] += size
    want = {(-1, 0, 0): 0.8 * 0.65, (0, -1, 0): 0.65, (0, 1, 0): 0.65, (0, 0, 1): 0.8}
    assert area.keys() == want.keys()
    np.testing.assert_allclose([area[n] for n in want], list(want.values()))
    edges = np.sort(np.stack([corners, np.roll(corners, -1, 1)], -1).reshape(-1, 2), 1)
    _, often = np.unique(edges, axis=0, return_counts=True)
    open_edges = edges[np.isin(np.arange(len(edges)), np.unique(edges, axis=0, return_index=True)[1][often == 1])]
    rim = places[open_edges].reshape(-1, 3)
    assert ((np.abs(rim[:, 2]) < 1e-9) | (np.abs(rim[:, 0] - 1.0) < 1e-9)).all()  # open below and behind alone
