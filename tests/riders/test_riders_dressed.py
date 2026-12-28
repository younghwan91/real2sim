"""What a dressed dummy is made of."""

from collections import Counter

import numpy as np
import pytest

from real2sim.riders import dressed
from real2sim.riders.seating import Seated, posture

SEATED = Seated(
    hip=(-1.930, 0.330, 0.529), pelvis=24.0, chest=-12.3, neck=-4.0, thigh=20.1, shin=48.5, knees=0.32, ankles=0.32, foot=30.0, hands=None
)  # fmt: skip


@pytest.fixture(scope="module")
def pieces() -> dict[str, dressed.Piece]:
    return {piece.name: piece for piece in dressed.dressed(posture(SEATED), dressed.DRIVER)}


def _rim(faces: np.ndarray) -> np.ndarray:
    """Edges that only one face has."""
    sides = Counter(tuple(sorted(e)) for f in faces.tolist() for e in zip(f, f[1:] + f[:1]) if e[0] != e[1])
    return np.array([e for e, n in sides.items() if n == 1])


def test_every_corner_is_carried_and_every_corner_is_used(pieces):
    for piece in pieces.values():
        assert np.allclose(piece.share.sum(1), 1) and piece.share.shape == (len(piece.x), len(piece.bodies))
        assert np.array_equal(np.unique(piece.faces), np.arange(len(piece.x))), piece.name


def test_shirt_and_shorts_are_open_where_they_end(pieces):
    at = posture(SEATED)
    shirt, shorts = pieces["shirt"], pieces["shorts"]
    rims = shirt.x[_rim(shirt.faces)].mean(1)
    assert len(rims) > 60
    lap, neck = at["pelvis"][1], at["neck"][1]
    near = [np.linalg.norm(rims - place, axis=1) < 0.25 for place in (lap, neck)]
    assert all(n.sum() > 20 for n in near)  # a hem and a collar
    assert len(_rim(shorts.faces)) > 60


def test_the_head_has_the_size_of_a_head(pieces):
    whole = np.concatenate([pieces[name].x for name in ("head", "head blue", "head yellow")])
    assert 0.145 < np.ptp(whole[:, 1]) < 0.16 and 0.19 < np.ptp(whole[:, 0]) < 0.23


def test_a_garment_is_one_piece(pieces):
    for name in ("shirt", "shorts"):
        faces = pieces[name].faces
        first = np.arange(faces.max() + 1)
        for _ in range(400):  # the smallest number spreads over everything that hangs together
            least = first[faces].min(1)
            before = first.copy()
            np.minimum.at(first, faces.ravel(), np.repeat(least, 4))
            if np.array_equal(first, before):
                break
        assert not first.any(), name
