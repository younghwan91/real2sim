"""A row of falling dominoes against the exact solver of planar.py: how far the blocks go, and when they fall.

Six rows are let fall that nobody could tell apart, and their means are compared. A single row is luck, for the exact
solver too: a hair decides which block hits which first. With a friction of 0.06 between the blocks the second one
ends 2 or 9 mm from its place, and with a restitution of 0.45 the last one goes 137 or 143 mm. That is why 0.45 is not
asked here: with two piles to choose from, the adapter is 2.8 mm off there with the lowest friction, and 0.7 to 1.2 mm
with the others. The first block is left out, because the stick is beside it and its place scatters by up to 2 cm.
"""

import numpy as np
import planar
import pytest
from checks import Thing, box, build, lean

from real2sim.contract import Params, Quantity, Rollout, Shape, load_engine

EXACT = {  # (friction on the table, between blocks, restitution): mm each block goes, ms until it leans by 30 degrees
    (0.193, 0.06, 0.0): ([-46.1, 6.6, 26.8, 41.5, 59.0, 144.6], [445.9, 496.1, 539.8, 579.0, 607.3, 625.4]),
    (0.22, 0.12, 0.0): ([-11.5, 24.8, 34.9, 42.6, 56.9, 88.9], [446.1, 498.2, 543.4, 584.7, 615.4, 636.9]),
    (0.22, 0.2, 0.0): ([10.9, 31.4, 38.4, 43.3, 55.4, 73.4], [450.2, 503.8, 551.0, 594.5, 627.4, 651.8]),
    (0.35, 0.3, 0.0): ([28.4, 35.3, 39.9, 42.4, 45.0, 50.3], [450.6, 507.1, 556.6, 603.1, 638.8, 665.4]),
    (0.193, 0.06, 0.31): ([-45.6, 2.1, 27.0, 41.6, 59.0, 145.9], [446.6, 496.6, 540.9, 579.6, 607.3, 625.3]),
    (0.22, 0.12, 0.31): ([-0.8, 24.9, 34.9, 42.4, 56.2, 90.0], [446.6, 498.7, 544.4, 585.5, 615.6, 636.9]),
    (0.22, 0.2, 0.31): ([13.0, 32.6, 39.0, 43.4, 55.0, 74.2], [451.1, 504.7, 552.4, 596.0, 628.1, 652.1]),
    (0.35, 0.3, 0.31): ([28.6, 35.3, 40.2, 43.1, 46.8, 50.2], [450.9, 507.6, 557.7, 604.5, 639.4, 665.7]),
}
FAR, LATE = 2.5, 4.0  # mm, root mean square over blocks 2 to 6, where five groups of six starts give 0.2 to 1.8; ms


def push(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    stick = planar.STICK
    pos = np.stack([stick["start"] + stick["speed"] * t, 0 * t, np.full(len(t), stick["height"])], -1)
    return pos, np.tile([np.sqrt(0.5), np.sqrt(0.5), 0, 0], (len(t), 1))  # it lies across the row


def candidate(table: float, block: float, restitution: float, start: np.ndarray) -> dict[str, float]:
    friction = {"block__support": table, "block__block": block, "block__stick": planar.STICK["friction"]}
    return (
        {f"/pairs/{pair}:friction": value for pair, value in friction.items()}
        | {f"/pairs/{pair}:restitution": restitution for pair in friction}
        | {f"/objects/b{k}:dx": dx for k, dx in enumerate(start)}
    )


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple, list[Rollout]]:
    size, stick = planar.SIZE, planar.STICK
    things = {f"b{k}": Thing(box(size, planar.ROUND), (x, 0, size[2] / 2)) for k, x in enumerate(planar.PLACES)}
    lying = Shape("capsule", [stick["radius"], 0.06])
    things["stick"] = Thing(lying, (stick["start"], 0, stick["height"]), role="driver", surface="stick", motion=push)
    scene = build(tmp_path_factory.mktemp("row"), things, planar.SECONDS)
    pairs = [k for k in candidate(0, 0, 0, np.zeros(0)) if k.endswith("friction")]
    params = Params({k: Quantity(0.2, "1", 0, 0, 5, "truth", "test") for k in pairs})
    candidates = [candidate(*case, start) for case in EXACT for start in planar.STARTS]
    made = iter(load_engine("mujoco", scene, params, threads=2).run(candidates))
    return {case: [next(made) for _ in planar.STARTS] for case in EXACT}


@pytest.mark.parametrize("case", EXACT, ids=lambda c: "-".join(map(str, c)))
def test_the_mean_row(case: tuple, rows: dict[tuple, list[Rollout]]) -> None:
    blocks = [f"b{k}" for k in range(len(planar.PLACES))]
    told = [
        planar.told(np.stack([r.pos[i][:, 0] for i in blocks], -1), np.stack([lean(r.quat[i]) for i in blocks], -1))
        for r in rows[case]
    ]
    far, late = (np.mean(mine, 0) - exact for mine, exact in zip(zip(*told), EXACT[case], strict=True))
    assert np.sqrt((far[1:] ** 2).mean()) <= FAR, far.round(1)
    assert np.abs(late).max() <= LATE, late.round(1)
