"""A car of seven plates, as arrays and as the text of its deck, for the tests of a crash.

The name is used nowhere else: several areas have a `conftest`, and only one can be imported by that name.
"""

import zipfile
from pathlib import Path

import numpy as np

from real2sim.contract import Axle, Part, Structure

PARTS = ("hood", "railinner", "sidepanel", "enginetransmission", "tirefrontleft", "tirerearleft", "headlightl")
LOOKS = ("paint", "bare", "paint", "engine", "rubber", "rubber", "lamp")
GROUPS = {"front rails": [1], "engine and gearbox": [3], "outer panels": [0, 2, 6], "wheels": [4, 5]}


def plate(corner: list[float], along: list[float], up: list[float], n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    nodes = np.array(corner) + u[..., None] * along + v[..., None] * up
    k = np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
    return nodes.reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)


def car() -> Structure:
    """Plates in the places of the things, 4.2 m long, 1.6 m wide; a wheel is a square around its axle."""
    places = [
        ([0, -0.7, 0.9], [-1, 0, 0], [0, 1.4, 0], 40, 10), ([0, 0.4, 0.4], [-1, 0, 0], [0, 0, 0.1], 40, 2),
        ([0, -0.8, 0.3], [-4.2, 0, 0], [0, 0, 0.7], 100, 6), ([-0.4, -0.4, 0.3], [0, 0.8, 0], [0, 0, 0.4], 6, 4),
        ([-1.1, -0.82, 0], [0.6, 0, 0], [0, 0, 0.6], 8, 8), ([-3.6, -0.82, 0], [0.6, 0, 0], [0, 0, 0.6], 8, 8),
        ([-0.3, -0.83, 0.7], [-0.2, 0, 0], [0, 0, 0.12], 4, 3),
    ]  # fmt: skip
    made = [plate(*place) for place in places]
    starts = np.cumsum([0, *(len(nodes) for nodes, _ in made)])
    nodes = np.concatenate([*(nodes for nodes, _ in made), [[-2.0, 0.0, 0.4]]])
    return Structure(
        nodes=nodes.astype(np.float32),
        node_ids=np.arange(len(nodes)) + 1,
        shells=np.concatenate([shells + start for (_, shells), start in zip(made, starts)]).astype(np.int32),
        shell_part=np.repeat(np.arange(len(made)), [len(shells) for _, shells in made]).astype(np.int32),
        solids=np.empty((0, 8), np.int32),
        solid_part=np.empty(0, np.int32),
        parts=[Part(i + 1, n, look, True, 0.001, 7890.0, 2e8, 10.0) for i, (n, look) in enumerate(zip(PARTS, LOOKS))],
        groups=GROUPS,
        axles=[Axle([4], [-0.8, 0.0, 0.3]), Axle([5], [-3.3, 0.0, 0.3])],
        sensors={"cg": len(nodes) - 1},
        source={},
    )


def archive(folder: Path) -> Path:
    """The zip of its deck, in tonnes, millimetres and seconds."""
    its, text = car(), "*KEYWORD\n*TITLE\nA CAR OF SEVEN PLATES\n"
    for part in its.parts:
        n = part.id
        text += f"*PART\n{n}_{part.name}\n{n:10d}{n:10d}{n:10d}\n*SECTION_SHELL\n{n:10d}         2\n{1.0:10.4f}\n"
        text += f"*MAT_PIECEWISE_LINEAR_PLASTICITY\n{n:10d} 7.8900E-9 2.0000E+5  0.300000 200.00000\n\n"
    for number, axle in enumerate(its.axles, 11):
        ids, place = [its.parts[row].id for row in axle.parts], [1e3 * x for x in axle.place]
        text += f"*SET_PART_LIST_TITLE\nrolls\n{number:10d}\n" + "".join(f"{i:10d}" for i in ids) + "\n"
        text += (
            f"*INITIAL_VELOCITY_GENERATION\n{number:10d}         1&OMEGA    &VEL\n"
            + "".join(f"{x:10.3f}" for x in place)
            + "\n"
        )
    text += "*DATABASE_HISTORY_NODE_ID\n" + "".join(
        f"{its.node_ids[row]:10d}{name}\n" for name, row in its.sensors.items()
    )
    text += "*NODE\n" + "".join(
        f"{i:8d}{1e3 * x:16.5f}{1e3 * y:16.5f}{1e3 * z:16.5f}\n" for i, (x, y, z) in zip(its.node_ids, its.nodes)
    )
    rows = zip(its.shell_part + 1, its.node_ids[its.shells])
    text += "*ELEMENT_SHELL\n" + "".join(
        f"{e:8d}{p:8d}" + "".join(f"{n:8d}" for n in corners) + "\n" for e, (p, corners) in enumerate(rows, 1)
    )
    with zipfile.ZipFile(folder / "plates.zip", "w") as pack:
        pack.writestr("plates/car.key", text + "*END\n")
    return folder / "plates.zip"
