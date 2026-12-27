"""A small sewn pillow, scenes around it and their numbers."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from real2sim.contract import Params, Quantity, Rope, Scene, Soft

HALF, HIGH, GAP = np.array([0.15, 0.10]), 0.035, 2e-3  # m: half its sides, half its height, from cloth to filling
CORNERS = [(0, 3, 1, 7), (0, 2, 3, 7), (0, 6, 2, 7), (0, 4, 6, 7), (0, 5, 4, 7), (0, 1, 5, 7)]  # a brick in six cells
NUMBERS = {
    "/materials/down:young": 3000.0, "/materials/down:poisson": 0.0, "/materials/down:loss": 0.5,
    "/materials/down:cover": 1000.0, "/materials/down:rub": 0.4, "/materials/down:bending": 1e-5,
    "/pairs/down__support:friction": 0.5, "/pairs/down__steel:friction": 0.5, "/objects/pillow:density": 60.0,
}  # fmt: skip


def bulge(x: np.ndarray) -> np.ndarray:
    return HIGH * (1 - (x[..., 0] / HALF[0]) ** 2) * (1 - (x[..., 1] / HALF[1]) ** 2)


def cloth(count: tuple[int, int] = (12, 8)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes, triangles and places on the cut cloth: a lens of two alike panels, its seam at half its height."""
    axes = [np.linspace(-h, h, n + 1) for h, n in zip(HALF, count)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    high, flat = bulge(grid), np.zeros_like(grid)
    for k in (0, 1):  # how long the way over the bulge is, from the middle on
        step = np.hypot(np.diff(grid[..., k], axis=k), np.diff(high, axis=k))
        run = np.concatenate([np.zeros_like(np.take(step, [0], k)), np.cumsum(step, k)], k)
        flat[..., k] = run - np.take(run, [count[k] // 2], k)
    number = np.arange(grid[..., 0].size).reshape(count[0] + 1, count[1] + 1)
    rim = np.ones_like(number, bool)
    rim[1:-1, 1:-1] = False
    below = number.copy()
    below[~rim] = number.size + np.arange((~rim).sum())
    a, b, c, d = (n.ravel() for n in (number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]))
    out = (grid[:-1, :-1] + grid[1:, 1:]).prod(
        -1
    ).ravel() > 0  # every diagonal points away from the middle, so that in a
    upper = np.concatenate(  # corner it does not join two nodes of the seam, on which both panels would lie
        [np.stack(np.where(out, one, other), -1) for one, other in (((a, b, c), (a, b, d)), ((a, c, d), (b, c, d)))]
    )
    lower = np.zeros(number.size, int)
    lower[number] = below
    places = np.concatenate([grid.reshape(-1, 2), grid[~rim]])
    height = np.concatenate([HIGH + high.ravel(), HIGH - high[~rim]])
    return (
        np.c_[places, height],
        np.concatenate([upper, lower[upper][:, ::-1]]),
        np.concatenate([flat.reshape(-1, 2), flat[~rim]]),
    )


def bricks(corners: np.ndarray) -> np.ndarray:
    """Cells of a grid of nodes, (X, Y, Z) numbers."""
    eight = [
        corners[tuple(slice(k, n - 1 + k) for k, n in zip(at, corners.shape))]
        for at in itertools.product((0, 1), repeat=3)
    ]
    return np.concatenate([np.stack([eight[k].ravel() for k in cell], -1) for cell in CORNERS])


def filling(count: tuple[int, int, int] = (6, 4, 2), share: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """What lies inside of the lens, up to `share` of its width: farther out it would be thinner than its cells."""
    grid = np.stack(np.meshgrid(*(np.linspace(-h, h, n + 1) * share for h, n in zip(HALF, count)), indexing="ij"), -1)
    level = np.linspace(-1, 1, count[2] + 1)
    nodes = np.concatenate(
        [np.repeat(grid[:, :, None], count[2] + 1, 2), HIGH + ((bulge(grid) - GAP)[..., None] * level)[..., None]], -1
    )
    return nodes.reshape(-1, 3), bricks(np.arange(nodes[..., 0].size).reshape(nodes.shape[:3]))


def cube(side: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    axes = [np.linspace(0, side, count + 1)] * 3
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1) - [side / 2, side / 2, 0]
    return grid.reshape(-1, 3), bricks(np.arange((count + 1) ** 3).reshape([count + 1] * 3))


def scene(folder: Path, seconds: float, body: tuple[np.ndarray, np.ndarray] | None = None, **changes) -> Scene:
    """The pillow with its cover, or a bare `body`. Every rigid thing in `changes["roles"]` is a ball of steel or,
    when it is a driver, a plate."""
    folder.mkdir(parents=True, exist_ok=True)
    roles = changes.pop("roles", {})
    shapes = {
        "dynamic": '<freejoint/><geom type="sphere" size="0.05"/>',
        "driver": '<geom type="box" size="0.2 0.2 0.01"/>',
    }
    parts = "".join(f'<body name="{i}">{shapes[role]}</body>' for i, role in roles.items())
    (folder / "scene.xml").write_text(f"<mujoco><worldbody>{parts}</worldbody></mujoco>")
    nodes, cells = body or filling()
    sewn = {}
    if body is None:
        x, faces, flat = cloth()
        sewn = {"cover0": {"pillow": x}, "cover_faces": {"pillow": faces}, "cover_flat": {"pillow": flat}}
    made = Scene(
        folder, roles=roles | {"pillow": "dynamic"}, surfaces=dict.fromkeys(roles, "steel") | {"pillow": "down"},
        metric=True, duration=seconds, record_hz=480.0, soft_hz=60.0, soft0={"pillow": nodes}, cells={"pillow":
        cells}, soft={"pillow": Soft("solid", 0.0 if body else 3e-4, "down", cover="tied" if body else "loose")},
        **sewn, **changes,
    )  # fmt: skip
    assert made.problems() == []
    return made


def ball(height: float, **rope) -> dict:
    """A ball at this height over the middle of the pillow, on a strap."""
    still = {
        "pos0": np.array([0, 0, height]),
        "quat0": np.array([1.0, 0, 0, 0]),
        "linvel0": np.zeros(3),
        "angvel0": np.zeros(3),
    }
    hand = {"speed": 0.15, "start": 0.05, "let_go": 0.2} | rope
    strap = Rope("strap", "ball", [0, 0, 0.05], [0, 0, height + 0.55], **hand)
    return {"roles": {"ball": "dynamic"}, "ropes": [strap]} | {k: {"ball": v} for k, v in still.items()}


def params(**changes: float | None) -> Params:
    """`changes`: young=2000.0 of the pillow's material, or a whole name; None takes a number away."""
    values = NUMBERS | {k if k.startswith("/") else f"/materials/down:{k}": v for k, v in changes.items()}
    return Params({k: Quantity(v, "1", 0, -1, 1e9, "truth", "test") for k, v in values.items() if v is not None})
