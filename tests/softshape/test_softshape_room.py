import numpy as np
import pytest
from softshape_mock import camera, pillow

from real2sim.contract import Refused, mesh
from real2sim.softshape import room
from real2sim.softshape.skin import _tube


def test_the_table_comes_back_from_pixels_on_its_edges():
    eye, corners = camera(), np.array([[-0.33, 0.58], [0.39, 0.60], [0.372, 1.24], [-0.348, 1.22]])
    at = lambda i, j, s: eye.project(np.append(corners[i] + s * (corners[j] - corners[i]), 0.0)[None])[0][0].tolist()
    front, left, right = [at(0, 1, 0.1), at(0, 1, 0.9)], [at(0, 3, 0.1), at(0, 3, 0.4)], [at(1, 2, 0.1), at(1, 2, 0.4)]
    found = np.array(room.table(eye, front, left, right, 1.24))
    assert np.abs(found - corners).max() < 0.02
    with pytest.raises(Refused, match="above_horizon"):
        room.table(eye, [[100, 50], [900, 50]], None, None, 1.2)


def test_a_strap_is_closed_and_goes_around_the_bar():
    strap = room.strap(0.025, 0.017, 0.8)
    f = strap.faces
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert mesh.solid(strap)[0] == pytest.approx(0.025 * 0.002 * 0.8, rel=0.15)
    beside = np.hypot(strap.vertices[:, 1], strap.vertices[:, 2] - 0.017)
    assert beside.min() > 0.0165 and strap.vertices[:, 2].min() == pytest.approx(-0.001, abs=1e-4)


def test_slabs_leave_air_to_the_cloth_beside_them():
    left, right = pillow((0.5, 0.65), 34, (-0.20, 0.9), 0.05), pillow((0.5, 0.65), 34, (0.235, 0.9), -0.03)
    cord, _ = _tube(left.vertices[left.seam], 0.002)
    joined = mesh.Mesh(
        np.concatenate([left.vertices, cord.vertices]), np.concatenate([left.faces, cord.faces + len(left.vertices)])
    )
    pieces = room.slabs(right, joined, (np.array([0.02, 0, 0]), np.array([1.0, 0, 0])))
    assert len(pieces) == 32
    assert room.air_between(joined.vertices, pieces) > 4.5e-4
    kept = sum(mesh.solid(p)[0] for p in pieces)
    assert kept > 0.7 * right.volume()


def test_a_hollow_at_the_seam_stays_hollow():
    """Where a seam is pressed inside, one convex piece would stand out over the drawn cloth by as much as the hollow is deep."""
    whole = pillow((0.5, 0.65), 34, (0.235, 0.9), 0.0)
    far = mesh.box((0.1, 0.1, 0.1))
    far = mesh.Mesh(far.vertices + [-1, 0, 0], far.faces)
    inner = whole.vertices.copy()
    seam = whole.table(1)[0, 6:21]  # of the left side, without its corners
    was = inner[seam].copy()
    inner[seam, 0] += 0.03
    pieces = room.slabs(whole.at(inner), far, (np.array([-0.05, 0, 0]), np.array([1.0, 0, 0])))
    middle = was[5:10] + [0.004, 0, 0]  # in the hollow
    assert room.air_between(middle, pieces) > 0.0
    assert room.air_between(middle, [mesh.hull(inner)]) < 0.0
