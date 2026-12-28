"""The dressed car: which sheet a sticker lands on, and what the pieces hang on."""

import numpy as np
import pytest
from test_car_surface import sheet

from real2sim.car.look import skin
from real2sim.car.look.modules import skin as module
from real2sim.contract import Part, Structure, call


@pytest.fixture(scope="module")
def car():
    """Two doors 0.9 m to the left and to the right, each with a flange 12 mm behind its lower half, and a floor between them."""
    nodes, shells, part, parts = [], [], [], []

    def add(name, look, x, faces):
        shells.append(faces + sum(len(n) for n in nodes))
        nodes.append(x)
        part.append(np.full(len(faces), len(parts)))
        parts.append(Part(len(parts) + 1, name, look, True, 0.001, 7800.0, 2e8, 1.0))

    flat, faces = sheet(lambda x, y: 0 * x, across=41, along=31)
    for name, y in (("doorfrontouterR", -0.9), ("doorfrontouter", 0.9)):
        upright = np.stack([flat[:, 0] - 0.3, np.full(len(flat), y), 0.4 + flat[:, 1]], 1)
        add(name, "paint", upright, faces)
        low = upright[:, 2] < 0.6
        kept = faces[low[faces].all(1)]
        used, row = np.unique(kept, return_inverse=True)
        add("sidepanel" + name[14:], "paint", upright[used] - [0, 0.012 * np.sign(y), 0], row.reshape(-1, 4))
    add("floor", "bare", np.stack([flat[:, 0] - 0.3, 4 * flat[:, 1] - 0.9, 0 * flat[:, 0] + 0.2], 1), faces)
    x = np.concatenate(nodes)
    return Structure(nodes=x.astype(np.float32), node_ids=np.arange(len(x)), shells=np.concatenate(shells).astype(np.int32),
                     shell_part=np.concatenate(part).astype(np.int32), solids=np.zeros((0, 8), np.int32),
                     solid_part=np.zeros(0, np.int32), parts=parts, source={"title": "two doors"})  # fmt: skip


def made(car, tmp_path, **params):
    car.save(tmp_path / "structure")
    job = call(module, {"structure": tmp_path / "structure"}, tmp_path / "out", params)
    made = job.outputs["skin"]
    from real2sim.contract import Skin

    return Skin.load(made)


def test_a_sticker_lies_on_the_outer_sheet_of_its_side_alone(car, tmp_path):
    sticker = {
        "picture": "label",
        "side": "right",
        "outline": "strip",
        "places": [[0.0, 0.5]],
        "size": [0.2, 0.1],
        "turn": 5.0,
    }
    out = made(car, tmp_path, stickers=[sticker])
    its = out.faces[out.group == out.groups.index("sticker_label")]
    corners = out.rest[its].astype(float)
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2
    assert np.allclose(corners[..., 1], -0.9) and abs(area / 0.02 - 1) < 1e-3
    # its picture stands upright and reads from left to right for somebody at the right side of the car
    uv, x = out.uv[its].reshape(-1, 2), corners.reshape(-1, 3)
    slope = np.linalg.lstsq(np.c_[x[:, [0, 2]], np.ones(len(x))], uv, rcond=None)[0]
    angle = np.radians(5)
    assert np.allclose(
        slope[:2].T,
        [[np.cos(angle) / 0.2, np.sin(angle) / 0.2], [-np.sin(angle) / 0.1, np.cos(angle) / 0.1]],
        atol=1e-3,
    )


def test_pieces_stand_on_the_door_and_go_with_it(car, tmp_path):
    out = made(car, tmp_path, pieces=[
        {"kind": "handle", "side": "right", "start": [-0.1, 0.7], "end": [0.1, 0.7]},
        {"kind": "mirror", "middle": [0.1, 1.05, 0.75], "size": [0.12, 0.2, 0.12], "arm": [0.15, 0.9, 0.7]},
    ])  # fmt: skip
    assert out.stiff.max() == 1
    handle, mirror = (out.rest[out.stiff == k] for k in (0, 1))
    assert handle[:, 1].min() < -0.925 and (np.unique(out.on[out.stiff == 0]) < len(out.on)).all()
    assert (car.nodes[np.unique(out.on[out.stiff == 0])][:, 1] < 0).all()
    assert (car.nodes[np.unique(out.on[out.stiff == 1])][:, 1] > 0).all() and mirror[:, 1].max() > 1.14


def test_what_nobody_knows_is_refused(car, tmp_path):
    from real2sim.contract import Refused

    with pytest.raises(Refused, match="spoiler"):
        made(car, tmp_path, pieces=[{"kind": "spoiler"}])
    with pytest.raises(Refused, match="beside"):
        made(car, tmp_path, pieces=[{"kind": "handle", "side": "right", "start": [3.0, 0.7], "end": [3.2, 0.7]}])
    assert skin.SIDES.keys() == {"right", "left", "top", "front", "rear"}


def test_parts_that_were_sprayed_for_the_test_wear_that_colour(car, tmp_path):
    out = made(car, tmp_path, sprayed=[{"color": "white", "parts": ["flo+r"]}])
    assert "spray_white" in out.groups and "floor" not in out.groups
    assert "paint" not in made(car, tmp_path, left_out=[p.name for p in car.parts if p.look == "paint"]).groups
