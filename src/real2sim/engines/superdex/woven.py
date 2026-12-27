"""The law of a woven cover in numpy: the measure for the C++ of `woven.patch`, which gives the same numbers triangle by triangle.

The unloaded cloth is its flat cut: x and y are the two yarns, and two panels that are sewn together lie on one another.

    W per area = cover/2 (l1 - 1)^2 + cover/2 (l2 - 1)^2 + shear/2 c^2

with the stretches l1 and l2 of the yarns. A mesh too coarse to fold takes yarns that push nothing: then l - 1 counts above 0 only.
c is the product of the two vectors that were the yarns' unit vectors: the sine of the angle by which they left the right angle, as
long as they keep their length. docs/contract.md has shear (1 - cos) of that angle: the same while it is small, but at 20 degrees this cloth
pulls back 6 % less and at 30 degrees 13 %. A strip pulled along a yarn has the stiffness `cover`, one along the bias
1 / (1 / (2 cover) + 1 / (4 shear)).
The seam is sewn (1 - gathered) times as long as in the flat cut. That is the length without load of the yarns that run along it
in the triangles at the seam, and of the seam itself, a cord of SEAM metres of doubled cloth, which only pulls.
"""

from __future__ import annotations

import subprocess

import numpy as np

SEAM = 0.02  # m
EVEN = 0.02  # of the shear stiffness: a weak even cloth besides, so that no direction is without any


def engine_numbers(cover: float, shear: float, gathered: float, pushes: bool = True) -> dict[str, float]:
    """What `ShellMaterialParams` takes for this cloth: a first Lame parameter below zero says that it is one."""
    mu = EVEN * shear
    return {
        "membrane_mu": mu,
        "membrane_lambda": -mu * ((0.5 if pushes else 0.75) + gathered),
        "membrane_strain_stiffening_scale": cover / mu,
        "membrane_collapse_barrier_scale": shear / mu,
    }


def energy(
    now: np.ndarray,
    rest: np.ndarray,
    beyond: np.ndarray,
    cover: float,
    shear: float,
    gathered: float,
    pushes: bool = True,
) -> float:
    """J in one triangle with its corners `now` (3, 3) m, which were `rest` (3, 2) in the flat cut. `beyond` (3, 2): there the
    flat cut has the third corner of the triangle beyond the edge opposite to each corner."""
    edges = np.stack([rest[1] - rest[0], rest[2] - rest[0]], 1)
    F = np.stack([now[1] - now[0], now[2] - now[0]], 1) @ np.linalg.inv(edges)
    total, unloaded = 0.0, np.ones(2)
    for i in range(3):
        a, b = (i + 1) % 3, (i + 2) % 3
        side = lambda x, a=a, b=b: np.linalg.det([rest[b] - rest[a], x - rest[a]])
        if side(rest[i]) * side(beyond[i]) > 0:  # the other panel: a seam, and half of its cord belongs to each side
            length = (1 - gathered) * np.linalg.norm(rest[b] - rest[a])
            total += cover * SEAM / 4 * length * max(np.linalg.norm(now[b] - now[a]) / length - 1, 0) ** 2
            unloaded[np.abs(rest[b] - rest[a]).argmax()] = 1 - gathered
    longer = np.linalg.norm(F, axis=0) / unloaded - 1
    longer = longer if pushes else np.maximum(longer, 0)
    yarns = cover / 2 * (unloaded * longer**2).sum()
    return float(total + abs(np.linalg.det(edges)) / 2 * (yarns + shear / 2 * (F[:, 0] @ F[:, 1]) ** 2))


def slope(now: np.ndarray, *rest: object, step: float = 1e-6) -> np.ndarray:
    """(9,) N, by differences."""
    ways = step * np.eye(9).reshape(9, 3, 3)
    return np.array([energy(now + d, *rest) - energy(now - d, *rest) for d in ways]) / (2 * step)


def check(program: list[str], seed: int = 0) -> str:
    """Compares the compiled cloth with this one. Raises when they differ; returns the largest differences."""
    rng, rows, cases = np.random.default_rng(seed), [], []
    laws = ((3000, 45, 0.08, 1), (1400, 45, 0.0, 1), (1000, 230, 0.2, 1), (3000, 45, 0.08, 0), (3000, 17, 0.2, 0))
    for cover, shear, gathered, pushes in laws:
        for k in range(30):
            rest = 0.013 * (np.array([[0, 0], [1, 0], [0, 1]]) + rng.uniform(-0.2, 0.2, (3, 2)))
            rest = rest[:, ::-1] if k % 2 else rest  # the lower panel is turned
            # The triangle beyond every edge, or where it is sewn that of the other panel
            beyond = rest[[1, 2, 0]] + rest[[2, 0, 1]] - rest
            sewn = rng.random(3) < (0.4 if k > 9 else 0)
            beyond[sewn] = rest[sewn] + 1e-3 * rng.uniform(-1, 1, (sewn.sum(), 2))
            turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            shape = np.array([[1, rng.uniform(-0.3, 0.3)], [0, 1], [0, 0]]) * rng.uniform(0.7, 1.2, 2)
            now = rest @ shape.T @ turn + rng.uniform(-0.1, 0.1, 3)
            rest, beyond, now = (x.astype(np.float32).astype(float) for x in (rest, beyond, now))
            cases.append((now, rest, beyond, cover, shear, gathered, bool(pushes)))
            rows.append(
                np.r_[cover, shear, gathered + (0 if pushes else 0.25), rest.ravel(), beyond.ravel(), now.ravel()]
            )
    text = "\n".join(" ".join(f"{v:.9g}" for v in row) for row in rows)
    out = subprocess.run(program, input=text, capture_output=True, text=True, check=True).stdout
    got = np.array([[float(v) for v in line.split()] for line in out.splitlines()])
    if got.shape != (len(rows), 1 + 9 + 81 + 81):
        raise AssertionError(f"the program gave {got.shape} numbers for {len(rows)} rows")
    worst = np.zeros(4)
    for case, line in zip(cases, got, strict=True):
        now, stiff = case[0], case[3] + case[4]
        W, force = energy(*case), slope(*case)
        ways = 3e-6 * np.eye(9).reshape(9, 3, 3)
        tangent = np.stack([slope(now + d, *case[1:]) - slope(now - d, *case[1:]) for d in ways], 1) / 6e-6
        size = max(np.abs(tangent).max(), 0.1 * stiff)
        projected = line[91:].reshape(9, 9)
        worst = np.maximum(
            worst,
            [
                abs(line[0] - W) / (abs(W) + 1e-4 * stiff * 1e-4),
                np.abs(line[1:10] - force).max() / (np.abs(force).max() + 1e-3 * stiff * 0.013),
                np.abs(line[10:91].reshape(9, 9) - tangent).max() / size,
                -np.linalg.eigvalsh((projected + projected.T) / 2).min() / size,
            ],
        )
    text = "energy {:.1e}, force {:.1e}, tangent {:.1e}, most negative mode {:.1e}".format(*worst)
    if (worst > [1e-3, 1e-3, 2e-3, 1e-4]).any():
        raise AssertionError(f"the compiled cloth is not the formula: {text}")
    return text
