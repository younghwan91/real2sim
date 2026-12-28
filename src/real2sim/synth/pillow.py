"""A pillow, a weight with a handle and the strap it hangs on: shapes that a formula gives, in their asset frames."""

from __future__ import annotations

import itertools

import numpy as np

from ..contract.mesh import Mesh, hull, join

HALF = np.array([0.30, 0.20, 0.11])  # m, from the middle of the pillow to its sides
ROUND = np.array([3.0, 3.0, 2.2])  # its shape: |x/a|^3 + |y/b|^3 + |z/c|^2.2 <= 1
PROFILE = [
    (0.060, 0.0),
    (0.066, 0.004),
    (0.082, 0.035),
    (0.085, 0.060),
    (0.078, 0.095),
    (0.050, 0.130),
]  # radius, height
# m: half its width, height of its underside above the foot, where the strap of the kept run holds it, and radius of the bar. A thicker
# one ends higher, and the film shows less of the strap while the weight hangs free
HANDLE = (0.080, 0.2583, 0.012)


def body(counts: tuple[int, int, int] = (13, 10, 7)) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (N, 3) and tetrahedra (C, 4) of the pillow, its middle at the origin: a grid of blocks, pressed into its shape."""
    lines = [0.65 * np.linspace(-1, 1, n) + 0.35 * np.sin(np.linspace(-1, 1, n) * np.pi / 2) for n in counts]
    cube = np.stack(np.meshgrid(*lines, indexing="ij"), -1).reshape(-1, 3)
    far = np.abs(cube).max(1)
    way = cube / np.maximum(far, 1e-12)[:, None]  # to the surface of the cube, and from there to that of the pillow
    nodes = cube * _reach(way)[:, None] * HALF
    number, cells = np.arange(len(cube)).reshape(counts), []
    for block in itertools.product(*(range(n - 1) for n in counts)):
        flip = np.array(block) % 2  # neighbours are mirrored, so that the mesh prefers no direction
        for order in itertools.permutations(np.eye(3, dtype=int)):
            corners = np.cumsum([[0, 0, 0], *order], axis=0)
            cells.append([number[tuple(block + np.abs(c - flip))] for c in corners])
    cells = np.array(cells)
    edges = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    turned = np.linalg.det(edges) < 0
    cells[turned] = cells[turned][:, [0, 2, 1, 3]]
    return nodes, cells


def _reach(way: np.ndarray) -> np.ndarray:
    """(N,) the factor that takes a point (N, 3) in units of HALF to the pillow's surface."""
    low, high = np.zeros(len(way)), np.ones(len(way))
    for _ in range(50):
        middle = (low + high) / 2
        outside = (np.abs(middle[:, None] * way) ** ROUND).sum(1) > 1
        low, high = np.where(outside, low, middle), np.where(outside, middle, high)
    return low


def skin(rings: int = 60, around: int = 240) -> Mesh:
    """Its surface, finer than its body: two halves that meet at the seam, each flat in its own half of the image."""
    angle = np.arange(around) * 2 * np.pi / around
    seam = np.stack([np.cos(angle), np.sin(angle)], -1)
    seam /= (np.abs(seam) ** ROUND[0]).sum(1, keepdims=True) ** (1 / ROUND[0])
    far = np.sin(np.linspace(0, np.pi / 2, rings + 1)[1:])  # rings lie close together at the seam
    high = np.broadcast_to((1 - far ** ROUND[0])[:, None, None] ** (1 / ROUND[2]), (rings, around, 1))
    half = np.concatenate([[[0, 0, 1.0]], np.concatenate([far[:, None, None] * seam, high], -1).reshape(-1, 3)])
    flat = np.concatenate([[[0, 0]], (np.arange(1, rings + 1)[:, None, None] / rings * seam).reshape(-1, 2)])
    faces = _rings(rings, around)
    uv = 0.5 + 0.48 * flat[faces]
    upper = Mesh(half * HALF, faces, uv)
    return join(upper, Mesh(half * [1, 1, -1] * HALF, faces[:, ::-1], [1, 0] + uv[:, ::-1] * [-1, 1]))


def rim(image: np.ndarray) -> np.ndarray:
    """(...,) how far places (..., 2) in one half of the image, 0 to 1 both ways, are from its middle: 1 at the seam."""
    return ((np.abs(image - 0.5) / 0.48) ** ROUND[0]).sum(-1) ** (1 / ROUND[0])


def _rings(rings: int, around: int) -> np.ndarray:
    """Faces between vertex 0 and `rings` rings of `around` vertices about it."""
    k, after = np.arange(around), np.roll(np.arange(around), -1)
    faces = [np.stack([0 * k, 1 + k, 1 + after], -1)]
    for a in 1 + around * np.arange(rings - 1):
        b = a + around
        faces += [np.stack([a + k, b + k, b + after], -1), np.stack([a + k, b + after, a + after], -1)]
    return np.concatenate(faces)


def weight(sides: int = 48) -> tuple[Mesh, Mesh]:
    """(round body, bar of the handle) of a kettlebell, its foot on z = 0. The body is convex, and all the mass is in it."""
    angle = np.arange(sides) * 2 * np.pi / sides
    ring = np.stack([np.cos(angle), np.sin(angle), 0 * angle], -1)
    round_body = hull(np.concatenate([r * ring + [0, 0, z] for r, z in PROFILE]))
    wide, under, radius = HANDLE
    way = np.linspace(-1, 1, 33)
    turn = np.pi / 2 * (1 - way * (0.6 + 0.4 * way**2))  # in shorter steps at the top, where the strap holds it
    lean, foot = 0.55 + 1.15 * np.sin(turn), 0.10  # it begins inside the body and leans outwards
    path = np.stack([wide * lean * np.cos(turn), 0 * turn, foot + (under + radius - foot) * np.sin(turn)], -1)
    return round_body, _tube(path, radius)


def _tube(path: np.ndarray, radius: float, around: int = 16) -> Mesh:
    """A round bar along a path in the plane y = 0, closed at both ends."""
    ahead = np.gradient(path, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    side = np.cross(ahead, [0, 1.0, 0])
    angle = np.arange(around) * 2 * np.pi / around
    round_it = np.cos(angle)[:, None, None] * side + np.sin(angle)[:, None, None] * np.array([0, 1.0, 0])
    rows, count = len(path), around + 1  # the last column is the first one again, at the other end of the image
    vertices = (path + radius * np.concatenate([round_it, round_it[:1]])).swapaxes(0, 1).reshape(-1, 3)
    a = (np.arange(rows - 1)[:, None] * count + np.arange(around)).ravel()
    faces = np.concatenate([np.stack([a, a + 1, a + count + 1], -1), np.stack([a, a + count + 1, a + count], -1)])
    image = np.stack(np.meshgrid(np.linspace(0.02, 0.8, rows), np.linspace(0.02, 0.98, count), indexing="ij"), -1)
    k = np.arange(1, around - 1)
    ends = np.concatenate([np.stack([0 * k, k + 1, k], -1), len(vertices) - count + np.stack([0 * k, k, k + 1], -1)])
    disc = np.stack([np.cos(angle), np.sin(angle)], -1) * 0.07
    caps = np.concatenate([disc[ends[: len(k)]] + [0.9, 0.2], disc[ends[len(k) :] % count] * [1, -1] + [0.9, 0.7]])
    faces, uv = np.concatenate([faces, ends]), np.concatenate([image.reshape(-1, 2)[faces], caps])
    return Mesh(vertices, faces[:, ::-1], uv[:, ::-1])
