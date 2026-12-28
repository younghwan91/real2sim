"""The right side of a car as an upright sheet, with a door mirror of plates on it, that goes along x and is stopped."""

import numpy as np

from real2sim.contract import Course, Impact, Obstacle, Quantity, Skin

SPEED = 15.0
HINGE = np.array([-1.3, -0.76, 0.96])
MIDDLE = HINGE + [0.0, -0.18, 0.04]  # of glass and cap


def _plate(
    middle: np.ndarray, across: tuple[int, int], wide: tuple[float, float], cells: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of an upright or level rectangle along two axes."""
    a, b = np.meshgrid(*(np.linspace(-w / 2, w / 2, cells + 1) for w in wide), indexing="ij")
    x = np.tile(np.asarray(middle, float), (a.size, 1))
    x[:, across[0]] += a.ravel()
    x[:, across[1]] += b.ravel()
    k = np.arange(a.size).reshape(a.shape)
    p, q, r, s = (v.ravel() for v in (k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]))
    return x, np.concatenate([np.stack([p, q, r], 1), np.stack([p, r, s], 1)])


def skin(side: bool = True) -> tuple[Skin, np.ndarray]:
    """With `side` False there is no sheet that a mirror could knock against. Also the nodes that all of it hangs on."""
    nodes, sheet = _plate(np.array([-1.3, -0.75, 0.9]), (0, 2), (2.6, 0.8), 13)
    pieces = {
        "foot": [("black", _plate(HINGE + [0, 0.005, 0], (0, 2), (0.05, 0.05), 2))],
        "housing": [("black", _plate(MIDDLE, (1, 2), (0.2, 0.1)))],
        "glass": [("mirror", _plate(MIDDLE - [0.05, 0, 0], (1, 2), (0.18, 0.09)))],
        "cap": [("paint", _plate(MIDDLE + [0.05, 0, 0], (1, 2), (0.2, 0.1)))],
    }
    groups = ["paint", "black", "mirror"]
    x, faces, group, stiff = (
        [nodes],
        [sheet if side else sheet[:1]],
        [np.zeros(len(sheet if side else sheet[:1]), int)],
        [np.full(len(nodes), -1)],
    )
    for number, shapes in enumerate(pieces.values()):
        for name, (corners, triangles) in shapes:
            faces.append(triangles + sum(map(len, x)))
            group.append(np.full(len(triangles), groups.index(name)))
            stiff.append(np.full(len(corners), number))
            x.append(corners)
    rest, faces, group, stiff = (np.concatenate(its) for its in (x, faces, group, stiff))
    foot = np.argsort(np.linalg.norm(nodes - HINGE, axis=1))[:8]
    on, shares = np.tile(foot, (len(rest), 1)), np.full((len(rest), 8), 1 / 8)
    on[: len(nodes)], shares[: len(nodes)] = np.arange(len(nodes))[:, None], np.eye(1, 8)
    many = len(faces)
    made = Skin(
        rest=rest.astype(np.float32), faces=faces.astype(np.int32), uv=np.zeros((len(rest), 2), np.float32), group=group.astype(np.int16),
        element=np.full(many, -1, np.int32), groups=groups, on=on.astype(np.int32), shares=shares.astype(np.float32),
        since=np.full(many, -np.inf, np.float32), until=np.full(many, np.inf, np.float32), stiff=stiff.astype(np.int16),
        source={"pieces": {f"mirror_right_{name}": k for k, name in enumerate(pieces)}, "hinges": {"mirror_right": {"at": HINGE.tolist(), "axis": [0.0, 0.0, 1.0]}}},
    )  # fmt: skip
    return made, nodes


def course(nodes: np.ndarray, slows: float, until: float = 0.12, end: float = 0.16) -> Course:
    """From the touch on it slows down by `slows` m/s2 for as long as `until`, or until it stands."""
    t = np.arange(-10, round(1000 * end) + 1) / 1000.0
    stops = np.clip(t, 0, min(until, SPEED / slows if slows else np.inf))
    way = SPEED * t - slows * stops**2 / 2 - slows * stops * (t - np.maximum(stops, 0)) * (t > stops)
    x = np.stack([nodes + [w, 5.0, 0.0] for w in way])
    T, wall = np.eye(4), np.eye(4)
    T[1, 3] = 5.0
    wall[:3, 3] = [30.0, 5.0, 0.0]
    told = Impact(
        Quantity(SPEED, "m/s", 0.0, 0, 40, "default", "a toy"),
        T,
        Obstacle("wall", wall.tolist(), [0.5, 2.0, 1.4], 0.6),
        end_s=end,
    )
    return Course(
        t=t, x0=x[0].astype(np.float32), move=np.stack([Course.way(p, x[0]) for p in x]), engine="mock@1", strain=np.zeros((1, 1), np.uint8),
        t_strain=np.zeros(1), gone=np.full(1, np.inf, np.float32), told=told.plain(), origin="a toy",
    )  # fmt: skip
