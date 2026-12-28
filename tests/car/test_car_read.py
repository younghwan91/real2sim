"""`car.read` on a deck of a few elements that is written here."""

import zipfile
from pathlib import Path

import numpy as np
import pytest

from real2sim.car.modules import read
from real2sim.contract import Archive, Refused, Structure, call

PART = """\
*PART
$# title
{name}
$#     pid     secid       mid
{id:10d}{id:10d}{id:10d}
"""
SHEET = """\
*SECTION_SHELL
{id:10d}        16                   3
{thick:10.6f}{thick:10.6f}{thick:10.6f}{thick:10.6f}
"""
STEEL = """\
*MAT_PIECEWISE_LINEAR_PLASTICITY
{id:10d} 7.8900E-9 2.0000E+5  0.300000 {strength:9.4f}

"""
SOLID = """\
*SECTION_SOLID
{id:10d}         1
*MAT_ELASTIC
{id:10d} 1.0000E-9 2.0000E+5  0.300000
"""
CAR = """\
*KEYWORD
$ a comment, with a comma
*TITLE
A SMALL CAR
*SET_PART_LIST_TITLE
rolls in front
        12
        30        40
*INITIAL_VELOCITY_GENERATION
        11         1     0.000&VEL       0.0000000 0.0000000
     0.000     0.000     0.000 0.0000000 1.0000000 0.0000000
        12         1&OMEGA    &VEL       0.0000000 0.0000000
 -500.0000 0.0000000   300.000 0.0000000 1.0000000 0.0000000
*DATABASE_HISTORY_NODE_ID
       800C.G. Global
       801Engine Top
"""
WALL = (
    "*KEYWORD\n"
    + PART.format(name="wall", id=1001)
    + "*NODE\n    9001           4600.0             0.0             0.0\n"
)
JOIN = "*KEYWORD\n*INCLUDE\ncar.key\n*INCLUDE_TRANSFORM\nwall.key\n        10\n"


def node(number: int, *place: float) -> str:
    return f"{number:8d}" + "".join(f"{x:16.6f}" if x else " " * 16 for x in place).rstrip() + "\n"


def element(*numbers: int) -> str:
    return "".join(f"{n:8d}" for n in numbers) + "\n"


def small_car() -> str:
    """A hood 1 m x 1 m at a height of 0.9 m, a block as the engine 0.2 m below it, the lid of a box inside the block, a tyre."""
    text = CAR
    for number, name, card in (
        (10, "1_hood", SHEET.format(id=10, thick=0.8) + STEEL.format(id=10, strength=270)),
        (20, "195_enginetransmission", SOLID.format(id=20)),
        (25, "163_shockhousingtopbrkt", SHEET.format(id=25, thick=2) + STEEL.format(id=25, strength=350)),
        (30, "435_tirefrontleft", SHEET.format(id=30, thick=5) + STEEL.format(id=30, strength=10)),
        (40, "639_BeamSpotWelds", ""),
    ):
        text += PART.format(name=name, id=number) + card
    square = [(0, 0), (0, 1000), (-1000, 1000), (-1000, 0)]
    text += "*NODE\n" + "".join(node(100 + i, x, y, 900) for i, (x, y) in enumerate(square))
    text += "".join(node(200 + i + 4 * k, x, y, z) for k, z in enumerate((300, 700)) for i, (x, y) in enumerate(square))
    text += "".join(node(300 + i, x / 2 - 200, y / 2 + 200, 500) for i, (x, y) in enumerate(square))
    text += "".join(
        node(400 + i, -500 + dx, -100, 300 + dz)
        for i, (dx, dz) in enumerate(((300, 0), (0, 300), (-300, 0), (0, -300)))
    )
    text += node(800, -500, 500, 500) + node(801, -500, 500, 700) + node(999, 5, 5, 5) + "*ELEMENT_SHELL\n"
    text += element(1, 10, 100, 101, 102, 102) + element(2, 10, 100, 102, 103) + element(3, 25, 300, 301, 302, 303)
    return text + element(4, 30, 400, 401, 402, 403) + "*ELEMENT_SOLID\n" + element(5, 20, *range(200, 208)) + "*END\n"


def zipped(folder: Path, **files: str) -> Path:
    with zipfile.ZipFile(folder / "car.zip", "w") as pack:
        for name, text in files.items():
            pack.writestr(f"some-car-v1/{name}.key", text)
    return folder / "car.zip"


def structure(folder: Path, **files: str) -> Structure:
    Archive(zipped(folder, **files), {"sha256": "abc"}).save(folder / "deck")
    call(read, {"deck": folder / "deck"}, folder / "out", {"source": {"credit": "somebody"}})
    return Structure.load(folder / "out" / "structure")


def test_a_car_is_read_from_its_zip(tmp_path: Path) -> None:
    car = structure(tmp_path, car=small_car(), wall=WALL, combine=JOIN)
    assert [part.name for part in car.parts] == ["hood", "enginetransmission", "shockhousingtopbrkt", "tirefrontleft"]
    assert [part.id for part in car.parts] == [10, 20, 25, 30]
    assert [part.look for part in car.parts] == ["paint", "engine", "bare", "rubber"]
    assert [part.outside for part in car.parts] == [True, True, False, True]  # the third lies within the engine
    np.testing.assert_allclose([part.thickness_m for part in car.parts], [0.0008, 0, 0.002, 0.005])
    np.testing.assert_allclose([part.density for part in car.parts], [7890, 1000, 7890, 7890])
    assert [part.yield_pa for part in car.parts] == [270e6, None, 350e6, 10e6]
    np.testing.assert_allclose([part.mass_kg for part in car.parts], [6.312, 400, 3.945, 7.101], rtol=1e-3)
    assert car.groups == {"steel": [0, 2, 3], "outer panels": [0], "engine and gearbox": [1], "wheels": [3]}
    assert car.source == {"title": "A SMALL CAR", "sha256": "abc", "credit": "somebody"}


def test_numbers_become_rows_and_millimetres_metres(tmp_path: Path) -> None:
    car = structure(tmp_path, car=small_car())
    assert (
        999 not in car.node_ids and len(car.nodes) == 4 + 8 + 4 + 4 + 2
    )  # what no element and no sensor has is left out
    hood = car.nodes[car.shells[0]]
    np.testing.assert_allclose(hood, [[0, 0, 0.9], [0, 1, 0.9], [-1, 1, 0.9], [-1, 1, 0.9]])
    assert car.shells[1, 3] == car.shells[1, 2]  # an empty fourth corner is the third again
    assert car.sensors.keys() == {"cg_global", "engine_top"}
    np.testing.assert_allclose(car.nodes[car.sensors["engine_top"]], [-0.5, 0.5, 0.7])
    assert [(axle.parts, axle.place) for axle in car.axles] == [([3], [-0.5, 0.0, 0.3])]


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ({"car": small_car().replace("*ELEMENT_SHELL\n", "*ELEMENT_SHELL_THICKNESS\n")}, "unknown_card"),
        ({"car": small_car() + "*NODE\n1,2.0,3.0,4.0\n"}, "free_format"),
        ({"car": small_car() + "*ELEMENT_SHELL\n" + element(9, 10, 100, 101, 102, 777)}, "missing_node"),
        ({"car": small_car() + "*ELEMENT_SHELL\n" + element(9, 11, 100, 101, 102, 103)}, "missing_part"),
    ],
)  # fmt: skip
def test_what_it_cannot_read_is_refused(tmp_path: Path, files: dict[str, str], code: str) -> None:
    with pytest.raises(Refused, match=code):
        structure(tmp_path, **files)


def test_a_zip_without_a_deck_is_refused(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "car.zip", "w") as pack:
        pack.writestr("README.md", "nothing")
    Archive(tmp_path / "car.zip").save(tmp_path / "deck")
    with pytest.raises(Refused, match="no_deck"):
        call(read, {"deck": tmp_path / "deck"}, tmp_path / "out")
