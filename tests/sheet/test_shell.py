"""A sheet in MuJoCo against exact shapes of thin strips, and the hand that lays it down."""

from pathlib import Path

import elastica
import numpy as np
import pytest

from real2sim.contract import Params, Quantity, Rollout, Scene, Soft
from real2sim.sheet import shell

G = 9.81
THICK, DENSITY = 3.2e-4, 780.0
WEIGHT = THICK * DENSITY * G  # N/m^2, card of 250 g/m^2
CARD = 5e-3  # N m
UP = [1.0, 0, 0, 0]


def strip(along: int, across: int, cell: float, start: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3), (C, 3): a level strip along x from `start`, its middle line at y = 0, one column of nodes after the other."""
    x, y = start + cell * np.arange(along + 1), cell * (np.arange(across + 1) - across / 2)
    nodes = np.stack([*np.meshgrid(x, y, indexing="ij"), np.zeros((along + 1, across + 1))], -1).reshape(-1, 3)
    number = np.arange(len(nodes)).reshape(along + 1, across + 1)
    a, b, c, d = number[:-1, :-1].ravel(), number[1:, :-1].ravel(), number[1:, 1:].ravel(), number[:-1, 1:].ravel()
    odd = np.add.outer(np.arange(along), np.arange(across)).ravel() % 2 == 1
    one = np.where(odd[:, None], np.stack([a, b, c], 1), np.stack([a, b, d], 1))
    two = np.where(odd[:, None], np.stack([a, c, d], 1), np.stack([b, c, d], 1))
    return nodes, np.concatenate([one, two])


def scene(
    folder: Path,
    seconds: float,
    nodes: np.ndarray,
    cells: np.ndarray,
    held: list[int] = (),
    way: np.ndarray | None = None,
    still: str = "",
    jaws: str = '<geom type="sphere" size="0.001"/>',
) -> Scene:
    """`way`: (T, 3) places of the hand every 1/240 s. `still`: MJCF geoms of a thing that does not move."""
    way = np.zeros((int(240 * seconds) + 2, 3)) if way is None else way
    at = " ".join(map(str, way[0]))
    hand = (
        f'<body name="hand" mocap="true" pos="{at}"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>{jaws}</body>'
    )
    thing = f'<body name="thing">{still}</body>' if still else ""
    text = f'<worldbody><geom name="support" type="plane" size="0 0 1"/>{hand if held else ""}{thing}</worldbody>'
    (folder / "mjcf").mkdir()
    (folder / "mjcf" / "scene.xml").write_text(f"<mujoco>{text}</mujoco>")
    roles = {"sheet": "dynamic"} | ({"hand": "driver"} if held else {}) | ({"thing": "static"} if still else {})
    driver = {"hand": np.arange(len(way)) / 240} if held else {}
    made = Scene(
        folder / "mjcf", roles, dict.fromkeys(roles, "steel") | {"sheet": "paper"}, metric=True, duration=seconds,
        driver_t=driver, driver_pos={i: way for i in driver}, driver_quat={i: np.tile(UP, (len(way), 1)) for i in driver},
        soft={"sheet": Soft("sheet", THICK, "card", {"hand": list(held)} if held else {})},
        soft0={"sheet": nodes}, cells={"sheet": cells},
    )  # fmt: skip
    assert made.problems() == []
    return made


def params(friction: float = 0.5, bending: float = CARD, density: float = DENSITY) -> Params:
    names = {"/materials/card:young": 2e9, "/materials/card:poisson": 0.0, "/materials/card:bending": bending,
             "/objects/sheet:density": density, "/pairs/paper__steel:friction": friction,
             "/pairs/paper__support:friction": friction}  # fmt: skip
    return Params({k: Quantity(v, "1", 0, 0, 1e12, "truth", "test") for k, v in names.items()})


def run(scene: Scene, numbers: Params, **settings: float) -> Rollout:
    if "thing" not in scene.roles:
        numbers.values.pop("/pairs/paper__steel:friction", None)
    made = shell.load(scene, numbers, **settings).run([{}])[0]
    assert made is not None and made.problems() == []
    return made


def rows(nodes: np.ndarray, across: int) -> np.ndarray:
    """(rows, 3) the middle line of a strip."""
    return nodes.reshape(-1, across + 1, 3).mean(1)


def test_level_card_gets_the_curl_that_its_weight_takes_away() -> None:
    """Without load a strip that is seen level bends up by w (L - s)^2 / (2 B) for every metre: every node within 0.2 mm of that curve."""
    length = 0.16
    cell = length / 19.5
    nodes, cells = strip(20, 4, cell, -cell / 2)  # the clamp lies in the middle of the first row, which is held
    unloaded, _ = shell.curl(nodes, cells, (12 * CARD / THICK**3, THICK, 0.0), WEIGHT / G, list(range(10)))
    s = np.linspace(0, length, 4001)
    angle = WEIGHT * (length**3 - (length - s) ** 3) / 6 / CARD
    line = rows(unloaded, 4)
    want = [np.interp(nodes[::5, 0], s, np.cumsum(part(angle)) * s[1]) for part in (np.cos, np.sin)]
    assert np.abs(line[2:, [0, 2]] - np.stack(want, 1)[2:]).max() < 2e-4
    assert line[-1, 2] > 0.015


def test_strip_over_the_edge_of_a_table(tmp_path: Path) -> None:
    """It lies on a box and hangs over by 12 cm: drop of the free end within 1.5 % of the exact one, which stands off the table behind the edge."""
    hanging, back, cell = 0.12, 0.22, 0.01
    nodes, cells = strip(34, 5, cell, -back)
    nodes[:, 2] = 0.3 + THICK / 2
    table = '<geom type="box" size="0.25 0.2 0.05" pos="-0.25 0 0.25"/>'
    end = rows(run(scene(tmp_path, 4, nodes, cells, still=table), params()).soft["sheet"][-1], 5)[-1]
    tip, _ = elastica.over_edge(hanging, WEIGHT, CARD)
    assert 0.3 + THICK / 2 - end[2] == pytest.approx(-tip[1], rel=0.015)


def test_strip_over_a_cylinder(tmp_path: Path) -> None:
    """Paper that hangs over a pipe of 10 cm: its ends within 0.5 mm of the exact ones, 115 mm below the middle of the pipe."""
    weight, bending, half = 250 * THICK * G, 2.5e-4, 0.2
    nodes, cells = strip(40, 5, 0.01, -half)
    nodes[:, 2] = 0.3 + 0.05 + THICK / 2 + 1e-4
    pipe = '<geom type="cylinder" size="0.05 0.2" pos="0 0 0.3" euler="90 0 0"/>'
    last = run(scene(tmp_path, 4, nodes, cells, still=pipe), params(bending=bending, density=250.0)).soft["sheet"][-1]
    line = rows(last, 5) - [0, 0, 0.3]
    tip, _ = elastica.on_cylinder(half, 0.05 + THICK / 2, weight, bending)
    ends = np.abs(line[[0, -1]][:, [0, 2]]).mean(0)
    assert np.abs(ends - np.abs(tip)).max() < 5e-4


@pytest.fixture(scope="module")
def laid(tmp_path_factory: pytest.TempPathFactory) -> tuple[Rollout, np.ndarray, float]:
    """A strip of card that hangs from a hand and is lowered on a smooth table to 10 cm: the run, its middle line at the end, its free length."""
    height, long, cell, speed = 0.1, 0.3, 0.01, 0.15
    nodes, cells = strip(30, 4, cell)
    tilt = np.radians(0.5)  # else nobody knows to which side it goes
    s = nodes[:, 0] - cell / 2
    start = long + 0.0005
    hanging = np.stack([s * np.sin(tilt), nodes[:, 1], start - s * np.cos(tilt)], 1)
    down = np.minimum(speed * np.arange(240 * 5 + 2) / 240, start - height - THICK / 2)
    way = np.stack([0 * down, 0 * down, start - down], 1)
    folder = tmp_path_factory.mktemp("laid")
    made = run(scene(folder, 5, hanging, cells, list(range(10)), way), params(friction=0.0))
    return made, rows(made.soft["sheet"][-1], 4), long - cell / 2


def test_strip_lowered_on_a_table_lies_as_the_elastica(laid: tuple[Rollout, np.ndarray, float]) -> None:
    """Every node in the air within 0.7 mm of the exact place at a height of 100 mm, and so is the free end on the table."""
    _, line, free = laid
    y, length = elastica.lowered(0.1, WEIGHT, CARD)
    s = 0.01 * np.arange(len(line)) - 0.005
    inside = (s > 0) & (s < length)
    want = np.stack([np.interp(s[inside] / length, elastica.LINE, y[k]) for k in (0, 1)], 1)
    assert np.linalg.norm(line[inside][:, [0, 2]] - [0, THICK / 2] - want, axis=1).max() < 7e-4
    assert line[-1, 0] == pytest.approx(y[0, -1] + free - length, abs=7e-4)


def test_sheet_hangs_still_before_it_touches(laid: tuple[Rollout, np.ndarray, float]) -> None:
    made, _, _ = laid
    first = made.contacts[0]["t"]
    before = made.soft_t < first - 0.02
    hand = np.array([made.at("hand", t)[0] for t in made.soft_t[before]])
    own = made.soft["sheet"][before] - hand[:, None]
    assert np.linalg.norm(own - own[0], axis=-1).max() < 3e-4
    assert made.squeeze.min() > 0.99
    assert made.overlap.max() < 8e-4  # it comes down 0.6 mm in a step
