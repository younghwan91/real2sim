"""The whole way from a film of a sheet to a run in which a hand lays it down, against what is true about the film."""

from pathlib import Path

import drawn_sheet
import numpy as np
import pytest

from real2sim.contract import Assets, Params, Poses, Quantity, Refused, Rollout, Scene, call, geom, media, mesh
from real2sim.sheet import modules
from real2sim.sheet.hand import joined


@pytest.fixture(scope="module")
def film(tmp_path_factory: pytest.TempPathFactory) -> drawn_sheet.Film:
    return drawn_sheet.film(tmp_path_factory.mktemp("film"))


@pytest.fixture(scope="module")
def placed(film: drawn_sheet.Film, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    folder = tmp_path_factory.mktemp("placed")
    given = {name: getattr(film, name).save(folder / "in" / name) for name in ("clip", "camera", "assets", "poses")}
    job = call(modules.place, given, folder / "out", film.params)
    return folder / "out", job.notes


def test_how_the_sheet_hangs(film: drawn_sheet.Film, placed: tuple[Path, dict]) -> None:
    """From one camera: tilt within 3 degrees, turn within 4, distance within 1.5 %."""
    _, notes = placed
    assert notes["tilt_deg"] == pytest.approx(np.degrees(np.arcsin(-film.normal[2])), abs=3)
    assert notes["turn_deg"] == pytest.approx(np.degrees(np.arctan2(film.normal[0], film.normal[1])), abs=4)
    assert notes["distance_m"] == pytest.approx(film.distance, rel=0.015)


def test_size_of_the_sheet(placed: tuple[Path, dict]) -> None:
    _, notes = placed
    assert notes["upper_mm"] == pytest.approx(1e3 * drawn_sheet.WIDE[0], rel=0.03)
    assert notes["lower_mm"] == pytest.approx(1e3 * drawn_sheet.WIDE[1], rel=0.03)
    assert notes["left_mm"] == pytest.approx(1e3 * drawn_sheet.HIGH, rel=0.03)


def test_way_of_the_hand_until_the_last_frame(film: drawn_sheet.Film, placed: tuple[Path, dict]) -> None:
    folder, _ = placed
    poses = Poses.load(folder / "poses")
    seen = poses.pos["tongs"] - poses.pos["tongs"][0]
    last = film.params["last"]
    assert np.isfinite(seen[: last + 1]).all() and np.isnan(seen[last + 1 :]).all()
    want = film.way[: last + 1]
    assert np.abs(seen[: last + 1] - want)[:, [0, 2]].max() < 1.2e-3  # 1.5 % of a way of 53 mm, and 0.1 px
    assert np.ptp(seen[: last + 1, 1]) < 1e-3  # nothing is known about a way along the view


def test_drawn_sheet_covers_the_filmed_one(film: drawn_sheet.Film, placed: tuple[Path, dict]) -> None:
    """The corners of its mesh lie on those of the film within 0.7 px of the clip's grid, 1 mm; the worst is the one between two torn sides."""
    folder, _ = placed
    assets, poses = Assets.load(folder / "assets"), Poses.load(folder / "poses")
    pos, quat = poses.pos["sheet"][0], poses.quat["sheet"][0]
    nodes = assets.nodes["sheet"] @ geom.quat_to_mat(quat).T + pos
    pixels = film.camera.project(assets.drawn("sheet", nodes))[0]
    want = film.camera.project(film.corners)[0]
    far = np.linalg.norm(pixels[:, None] - want[None], axis=-1).min(0)
    assert far.max() < 0.7


def test_photographs(film: drawn_sheet.Film, placed: tuple[Path, dict]) -> None:
    """The sheet keeps its green under the tongs, and the tongs stand where they were filmed, with a bar above that no picture shows."""
    folder, _ = placed
    assets, poses = Assets.load(folder / "assets"), Poses.load(folder / "poses")
    sheet, tongs = (media.read_image(assets.meshes / assets.get(i).texture).astype(float) for i in ("sheet", "tongs"))
    assert np.abs(np.median(sheet[100:660, 100:500], (0, 1)) - drawn_sheet.GREEN).max() < 4
    assert (np.abs(sheet[100:660, 100:500] - drawn_sheet.GREEN).max(-1) < 25).mean() > 0.99
    skin = mesh.read_obj(assets.visual_path("tongs")).moved(poses.pos["tongs"][0], poses.quat["tongs"][0])
    pixels = film.camera.project(skin.vertices)[0]
    tip = np.array(film.params["axis"][0])
    seen = pixels[(pixels[:, 1] > 5) & (pixels[:, 1] < tip[1] - 6)]
    assert np.abs(np.abs(seen[:, 0] - tip[0]) - 5.5).max() < 0.7  # it was drawn 11 px wide
    assert pixels[:, 1].max() == pytest.approx(tip[1], abs=1.5)
    assert np.ptp(skin.vertices[:, 2]) == pytest.approx(0.3, abs=0.01)
    assert (tongs[:10] < 30).all()


def test_two_runs_become_one(film: drawn_sheet.Film, tmp_path: Path) -> None:
    t, soft_t = np.arange(11) / 480, np.arange(2) / 60
    still = {"pos": np.zeros((11, 3)), "quat": np.tile([1.0, 0, 0, 0], (11, 1))}

    def one(name: str, there: float) -> Rollout:
        place = still["pos"] + [there, 0, 0]
        return Rollout(t, {"mound": place}, {"mound": still["quat"]}, 0 * t, [], "mujoco@4.2.0", {}, soft_t,
                       {name: np.zeros((2, 3, 3), np.float32)}, unloaded={name: np.zeros((3, 3))}, squeeze=1 + 0 * t)  # fmt: skip

    both = joined(one("pillow", 0.0), one("sheet", 0.0))
    assert set(both.soft) == {"pillow", "sheet"} and both.problems() == []
    with pytest.raises(Refused, match="in_both"):
        joined(one("pillow", 0.0), one("sheet", 0.01))
    with pytest.raises(Refused, match="in_both"):
        joined(one("sheet", 0.0), one("sheet", 0.0))


def test_hand_lays_it_down(film: drawn_sheet.Film, placed: tuple[Path, dict], tmp_path: Path) -> None:
    folder, _ = placed
    given = {"camera": film.camera.save(tmp_path / "camera"), "assets": folder / "assets", "poses": folder / "poses"}
    call(modules.scene, given, tmp_path / "scene", {"even": [15, 30], "seconds": 5.5})
    numbers = {"/materials/card:young": 2e9, "/materials/card:poisson": 0.2, "/materials/card:bending": 5e-3, "/objects/sheet:density": 780.0,
               "/pairs/cotton__paper:friction": 0.4, "/pairs/paper__support:friction": 0.4, "/drivers/tongs:leads": 1.0}  # fmt: skip
    params = Params({k: Quantity(v, "1", 0, 0, 1e12, "truth", "test") for k, v in numbers.items()}).save(
        tmp_path / "params"
    )
    call(modules.roll, {"scene": tmp_path / "scene/scene", "params": params}, tmp_path / "roll", {})
    scene, rollout = Scene.load(tmp_path / "scene/scene"), Rollout.load(tmp_path / "roll/rollout")
    nodes, first = rollout.soft["sheet"], rollout.contacts[0]
    assert {first["a"], first["b"]} == {"mound", "sheet"}
    assert 30 * first["t"] == pytest.approx(film.touch, abs=1.5)
    assert np.linalg.norm(nodes[0] - scene.soft0["sheet"], axis=1).max() < 2e-4
    before = rollout.t < first["t"] - 0.01
    way = np.stack([np.interp(rollout.t[before], scene.driver_t["tongs"], x) for x in scene.driver_pos["tongs"].T], 1)
    assert np.abs(rollout.pos["tongs"][before] - way).max() < 2e-4  # until then the hand goes its way
    push = np.abs(rollout.driver_force["tongs"][-200:])
    assert np.median(push.max(1)) < 5 and push.max() < 15  # N, it stands on the bent card and does not press
    assert rollout.overlap.max() < 2e-3
    height = rollout.pos["tongs"][:, 2]
    assert np.ptp(height[-100:]) < 1e-3 and height[0] - height[-1] > 0.12
    lower = nodes[:, scene.soft0["sheet"][:, 2].argmin()]
    assert (
        np.linalg.norm((lower[-1] - lower[int(60 * first["t"])])[:2]) < 0.045
    )  # the sheet leads the hand, not the hand the sheet
