"""The dressed car: which sheet a sticker lands on, and what the pieces hang on."""

from dataclasses import replace

import numpy as np
import pytest
from test_car_surface import sheet

from real2sim.car.look import outside
from real2sim.car.look.modules import skin as module
from real2sim.contract import Axle, Part, Structure, call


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
    handle, mirror = out.rest[out.stiff == 0], out.rest[out.stiff > 0]
    assert handle[:, 1].min() < -0.925 and (np.unique(out.on[out.stiff == 0]) < len(out.on)).all()
    assert (car.nodes[np.unique(out.on[out.stiff == 0])][:, 1] < 0).all()
    assert (car.nodes[np.unique(out.on[out.stiff > 0])][:, 1] > 0).all() and mirror[:, 1].max() > 1.14


def test_a_door_mirror_can_be_taken_apart(car, tmp_path):
    size, arm = np.array([0.12, 0.2, 0.12]), np.array([0.12, 0.9, 0.7])
    out = made(car, tmp_path, pieces=[{"kind": "handle", "side": "right", "start": [-0.1, 0.7], "end": [0.1, 0.7]},
                                      {"kind": "mirror", "middle": [0.1, 1.05, 0.75], "size": size, "arm": arm}])  # fmt: skip
    assert out.source["pieces"] == {
        f"mirror_left_{name}": k for k, name in enumerate(("foot", "housing", "glass", "cap"), 1)
    }
    assert out.source["title"] == "two doors"
    hinge = out.source["hinges"]["mirror_left"]
    assert hinge["axis"] == [0.0, 0.0, 1.0] and 0.01 < np.linalg.norm(hinge["at"] - arm) < 0.04
    group = lambda k: {out.groups[g] for g in np.unique(out.group[out.stiff[out.faces[:, 0]] == k])}
    assert [group(k) for k in (1, 2, 3, 4)] == [{"black"}, {"black"}, {"mirror"}, {"paint"}]
    cap, housing = (out.rest[out.stiff == k] for k in (4, 2))
    under = housing[np.abs(housing[:, 1] - 1.05) < 0.06]  # behind the cap there is something when it has gone
    assert under[:, 0].max() > 0.12 and cap[:, 0].max() - under[:, 0].max() < 0.01


def test_the_paint_of_a_mirror_ends_in_straight_lines(car, tmp_path):
    middle, size = np.array([0.1, 1.05, 0.75]), np.array([0.12, 0.2, 0.12])
    out = made(car, tmp_path, pieces=[{"kind": "mirror", "middle": middle, "size": size, "arm": [0.15, 0.9, 0.7]}])
    its = out.faces[(out.group == out.groups.index("paint")) & (out.element < 0)]
    edges = np.sort(np.concatenate([its[:, [0, 1]], its[:, [1, 2]], its[:, [2, 0]]]), 1)
    edges, times = np.unique(edges, axis=0, return_counts=True)
    rim = (out.rest[np.unique(edges[times == 1])] - middle) / size
    assert len(rim) > 40 and np.minimum(np.abs(rim[:, 0] + 0.36), np.abs(rim[:, 2] + 0.36)).max() < 1e-4


def test_a_wheel_house_is_closed_behind_the_wheel(car, tmp_path):
    out = made(
        car,
        tmp_path,
        pieces=[
            {"kind": "liner", "axle": [0.0, 0.3], "radius": 0.2, "across": [-0.7, -0.88], "start": -20, "end": 200}
        ],
    )
    assert out.stiff.max() == 7  # it goes with the edge of the arch in pieces, as that is crushed
    x = out.rest[out.stiff >= 0] - [0.0, 0.0, 0.3]
    assert np.allclose(np.hypot(x[:, 0], x[:, 2]), 0.2, atol=1e-5) and np.allclose(
        [x[:, 1].min(), x[:, 1].max()], [-0.88, -0.7]
    )
    assert abs(x[:, 2].min() + 0.2 * np.sin(np.radians(20))) < 1e-5 and "liner" in out.groups


def test_nothing_is_tied_to_a_wheel(car, tmp_path):
    """The flange behind the door is taken for a tyre: it is nearer to the liner than the door, but it turns."""
    names = {"sidepanel": "tirefrontleft", "sidepanelR": "tirefrontright"}
    parts = [replace(p, name=names.get(p.name, p.name)) for p in car.parts]
    liner = {"kind": "liner", "axle": [0.0, 0.3], "radius": 0.2, "across": [-0.7, -0.88], "start": 20, "end": 160}
    out = made(replace(car, parts=parts), tmp_path, pieces=[liner])
    turning = np.unique(
        car.shells[np.isin(car.shell_part, [k for k, p in enumerate(parts) if p.name.startswith("tire")])]
    )
    assert (
        "tyre" in out.groups and not np.isin(out.on[(out.stiff >= 0)][out.shares[out.stiff >= 0] != 0], turning).any()
    )


def test_a_cover_goes_smoothly_through_the_lines_that_it_is_given(car, tmp_path):
    y = np.linspace(-0.6, 0.6, 5)
    lines = [np.stack([0.1 - 0.1 * y**2, y, 0 * y + 0.3], 1), np.stack([-0.1 - 0.1 * y**2, y, 0.05 * y + 0.32], 1)]
    out = made(car, tmp_path, pieces=[{"kind": "cover", "lines": [line.tolist() for line in lines]}])
    x = out.rest[out.stiff >= 0]
    front, rear = (x[np.abs(x[:, 0] + 0.1 * x[:, 1] ** 2 - at) < 2e-3] for at in (0.1, -0.1))
    assert (
        out.stiff.max() == 7
        and np.abs(front[:, 2] - 0.3).max() < 1e-3
        and np.abs(rear[:, 2] - 0.32 - 0.05 * rear[:, 1]).max() < 1e-3
    )
    assert len(front) > 40 and len(rear) > 40


def test_the_paint_of_a_mirror_ends_in_straight_lines(car, tmp_path):
    middle, size = np.array([0.1, 1.05, 0.75]), np.array([0.12, 0.2, 0.12])
    out = made(car, tmp_path, pieces=[{"kind": "mirror", "middle": middle, "size": size, "arm": [0.15, 0.9, 0.7]}])
    its = out.faces[(out.group == out.groups.index("paint")) & (out.element < 0)]
    edges = np.sort(np.concatenate([its[:, [0, 1]], its[:, [1, 2]], its[:, [2, 0]]]), 1)
    edges, times = np.unique(edges, axis=0, return_counts=True)
    rim = (out.rest[np.unique(edges[times == 1])] - middle) / size
    assert len(rim) > 40 and np.minimum(np.abs(rim[:, 0] + 0.36), np.abs(rim[:, 2] + 0.36)).max() < 1e-4


def test_a_wheel_house_is_closed_behind_the_wheel(car, tmp_path):
    out = made(
        car,
        tmp_path,
        pieces=[
            {"kind": "liner", "axle": [0.0, 0.3], "radius": 0.2, "across": [-0.7, -0.88], "start": -20, "end": 200}
        ],
    )
    assert out.stiff.max() == 7  # it goes with the edge of the arch in pieces, as that is crushed
    x = out.rest[out.stiff >= 0] - [0.0, 0.0, 0.3]
    assert np.allclose(np.hypot(x[:, 0], x[:, 2]), 0.2, atol=1e-5) and np.allclose(
        [x[:, 1].min(), x[:, 1].max()], [-0.88, -0.7]
    )
    assert abs(x[:, 2].min() + 0.2 * np.sin(np.radians(20))) < 1e-5 and "liner" in out.groups


def test_nothing_is_tied_to_a_wheel(car, tmp_path):
    """The flange behind the door is taken for a tyre: it is nearer to the liner than the door, but it turns."""
    names = {"sidepanel": "tirefrontleft", "sidepanelR": "tirefrontright"}
    parts = [replace(p, name=names.get(p.name, p.name)) for p in car.parts]
    liner = {"kind": "liner", "axle": [0.0, 0.3], "radius": 0.2, "across": [-0.7, -0.88], "start": 20, "end": 160}
    out = made(replace(car, parts=parts), tmp_path, pieces=[liner])
    turning = np.unique(
        car.shells[np.isin(car.shell_part, [k for k, p in enumerate(parts) if p.name.startswith("tire")])]
    )
    assert (
        "tyre" in out.groups and not np.isin(out.on[(out.stiff >= 0)][out.shares[out.stiff >= 0] != 0], turning).any()
    )


def test_a_cover_goes_smoothly_through_the_lines_that_it_is_given(car, tmp_path):
    y = np.linspace(-0.6, 0.6, 5)
    lines = [np.stack([0.1 - 0.1 * y**2, y, 0 * y + 0.3], 1), np.stack([-0.1 - 0.1 * y**2, y, 0.05 * y + 0.32], 1)]
    out = made(car, tmp_path, pieces=[{"kind": "cover", "lines": [line.tolist() for line in lines]}])
    x = out.rest[out.stiff >= 0]
    front, rear = (x[np.abs(x[:, 0] + 0.1 * x[:, 1] ** 2 - at) < 2e-3] for at in (0.1, -0.1))
    assert (
        out.stiff.max() == 7
        and np.abs(front[:, 2] - 0.3).max() < 1e-3
        and np.abs(rear[:, 2] - 0.32 - 0.05 * rear[:, 1]).max() < 1e-3
    )
    assert len(front) > 40 and len(rear) > 40


def test_what_nobody_knows_is_refused(car, tmp_path):
    from real2sim.contract import Refused

    with pytest.raises(Refused, match="spoiler"):
        made(car, tmp_path, pieces=[{"kind": "spoiler"}])
    with pytest.raises(Refused, match="beside"):
        made(car, tmp_path, pieces=[{"kind": "handle", "side": "right", "start": [3.0, 0.7], "end": [3.2, 0.7]}])
    assert outside.SIDES.keys() == {"right", "left", "top", "front", "rear"}


def test_parts_that_were_sprayed_for_the_test_wear_that_colour(car, tmp_path):
    out = made(car, tmp_path, sprayed=[{"color": "white", "parts": ["flo+r"]}])
    assert "spray_white" in out.groups and "floor" not in out.groups
    assert "paint" not in made(car, tmp_path, left_out=[p.name for p in car.parts if p.look == "paint"]).groups


def solid_wheel():
    """The face of a wheel on the right side as rings of elements around an axle, and a pane in two sheets above it."""
    turn, radius = np.arange(60) * 2 * np.pi / 60, np.linspace(0.03, 0.18, 11)
    r, a = np.meshgrid(radius, turn, indexing="ij")
    nodes = np.stack([1 + r * np.cos(a), np.full(r.shape, -0.8), 0.3 + r * np.sin(a)], -1).reshape(-1, 3)
    k, j = (x.ravel() for x in np.meshgrid(np.arange(10), np.arange(60), indexing="ij"))
    shells = np.stack([k * 60 + j, k * 60 + 60 + j, k * 60 + 60 + (j + 1) % 60, k * 60 + (j + 1) % 60], 1)
    flat, faces = sheet(lambda x, y: 0 * x, across=8, along=8)
    panes = [flat + [0, 0, 1.0], flat + [0, 0, 1.002]]
    x = np.concatenate([nodes, *panes]).astype(np.float32)
    all_ = np.concatenate([shells, faces + len(nodes), faces + len(nodes) + len(flat)])
    part = np.repeat([0, 1, 2], [len(shells), len(faces), len(faces)])
    named = [("tirefrontriminnerright", "wheel"), ("windshield", "glass"), ("windshield-midlayer", "glass")]
    return Structure(nodes=x, node_ids=np.arange(len(x)), shells=all_.astype(np.int32), shell_part=part.astype(np.int32),
                     solids=np.zeros((0, 8), np.int32), solid_part=np.zeros(0, np.int32), axles=[Axle([0], [1.0, 0.0, 0.3])],
                     parts=[Part(i + 1, n, look, True, 0.002, 7800.0, None, 1.0) for i, (n, look) in enumerate(named)],
                     source={"title": "a wheel and a pane"})  # fmt: skip


def test_a_steel_wheel_gets_its_holes_and_nuts(tmp_path):
    car = solid_wheel()
    plain = made(car, tmp_path)
    out = made(car, tmp_path, wheels=[{"part": "tirefrontriminnerright", "holes": 10.0, "nuts": 0.0}])

    def rim(skin):
        corners = skin.rest[skin.faces[skin.group == skin.groups.index("rim")]].astype(float)
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2
        return area, corners.reshape(-1, 3)

    (before, _), (after, x) = rim(plain), rim(out)
    assert abs((before - after) / (16 * np.pi * 0.0135**2) - 1) < 0.07
    middle = np.array([1 + 0.147 * np.cos(np.radians(10)), -0.8, 0.3 + 0.147 * np.sin(np.radians(10))])
    assert np.linalg.norm(x - middle, axis=1).min() > 0.0125
    nuts = out.rest[out.stiff == 0]
    assert out.stiff.max() == 0 and nuts[:, 1].min() < -0.815
    assert out.uv[out.faces[out.group == out.groups.index("rim")]].max() < 0.5


def test_the_sheet_that_holds_shows_the_cracks_of_the_one_in_front(tmp_path):
    car = solid_wheel()
    out = made(car, tmp_path)
    pane = out.element[np.isin(out.group, [k for k, g in enumerate(out.groups) if g in ("window_front", "frit")])]
    assert (car.shell_part[pane] == 1).all() and len(np.unique(pane)) == (car.shell_part == 1).sum()


def test_a_side_window_is_one_even_bend(tmp_path):
    """The nodes along the edge of a pane were pulled to its frame; the drawn pane goes on as its middle does, and turns with the door."""
    flat, faces = sheet(lambda x, y: 0.3 * x * x, across=31, along=21)
    pulled = flat.copy()
    pulled[flat[:, 0] < 0.02, 2] += 0.0015
    x = np.stack([pulled[:, 0], -0.7 - pulled[:, 2], pulled[:, 1]], 1).astype(np.float32)
    car = Structure(nodes=x, node_ids=np.arange(len(x)), shells=faces.astype(np.int32), shell_part=np.zeros(len(faces), np.int32),
                    solids=np.zeros((0, 8), np.int32), solid_part=np.zeros(0, np.int32), source={"title": "a pane"},
                    parts=[Part(1, "doorrearwindowR", "glass", True, 0.0034, 2500.0, None, 1.0)])  # fmt: skip
    out = made(car, tmp_path)
    assert np.abs(out.rest[:, 1] + 0.7 + 0.3 * out.rest[:, 0] ** 2).max() < 2e-4
    turn = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    now = np.einsum("vk,vkj->vj", out.shares, (car.nodes @ turn.T + 1)[out.on])
    assert np.abs(now - (out.rest @ turn.T + 1)).max() < 1e-5


def test_a_picture_on_one_material_and_its_mirror_image_on_the_other_side(car, tmp_path):
    """The lens of a lamp takes the picture that the film shows of it; the lamp on the other side takes the same one turned round."""
    lens = {"material": "lamp_cover", "points": [[-0.1, 0.65], [0.1, 0.65], [0.1, 0.8], [-0.1, 0.8]]}
    picture = {"picture": "lamp", "outline": "strip", "places": [[0.0, 0.7]], "size": [0.4, 0.3], "on": ["lamp_cover"]}
    out = made(car, tmp_path, areas=[{"side": s, **lens} for s in ("right", "left")],
               stickers=[{"side": "right", **picture}, {"side": "left", "mirrored": True, **picture}])  # fmt: skip
    its = out.faces[out.group == out.groups.index("sticker_lamp")]
    assert "lamp_cover" not in out.groups and "paint" in out.groups
    x, uv = out.rest[its].reshape(-1, 3), out.uv[its].reshape(-1, 2)
    assert np.ptp(x[:, 0]) < 0.21 and np.allclose(uv[:, 0], x[:, 0] / 0.4 + 0.5, atol=1e-5)
    assert np.allclose(uv[:, 1], (x[:, 2] - 0.7) / 0.3 + 0.5, atol=1e-5)
