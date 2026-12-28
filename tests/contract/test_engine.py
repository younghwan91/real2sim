"""Values that belong to one take move its start and its driver, and nothing else."""

import numpy as np
import pytest

from real2sim.contract import ArtifactError, Params, Quantity, Refused, Scene, geom, only_simulated, placed


def value(x: float) -> Quantity:
    return Quantity(x, "1", 0.1, -1, 2, "estimated", "test")


def test_start_offsets_and_delay() -> None:
    lying = geom.rotvec_to_quat(np.array([np.pi / 2, 0, 0]))
    scene = Scene(
        roles={"red": "dynamic", "blue": "dynamic", "stick": "driver"},
        pos0={"red": np.array([1.0, 2, 3]), "blue": np.zeros(3)},
        quat0={"red": lying, "blue": lying},
        driver_t={"stick": np.array([0.0, 1.0])},
    )
    values = {"/objects/red:dx": 0.1, "/objects/red:dy": -0.2, "/objects/red:dyaw": 0.3, "/drivers/stick:delay": 0.05}
    moved = placed(scene, values | {"/objects/red:density": 500.0})
    np.testing.assert_allclose(moved.pos0["red"], [1.1, 1.8, 3])
    vertical_turn = geom.quat_mul(moved.quat0["red"], geom.quat_conj(lying))
    np.testing.assert_allclose(geom.quat_to_rotvec(vertical_turn), [0, 0, 0.3], atol=1e-12)
    np.testing.assert_allclose(moved.driver_t["stick"], [0.05, 1.05])
    np.testing.assert_array_equal(moved.quat0["blue"], lying)
    np.testing.assert_allclose(scene.pos0["red"], [1, 2, 3], err_msg="the scene itself must not change")


def test_what_is_shared_between_takes(tmp_path) -> None:
    names = (
        "/pairs/block__block:friction",
        "/pairs/block__block:rolling",
        "/objects/red:density",
        "/objects/red:dx",
        "/drivers/stick:delay",
        "/drivers/stick:leads",
    )
    params = Params({n: value(0.3) for n in names})
    assert set(params.shared().values) == set(names[:3])
    Params.load(params.save(tmp_path / "p"))
    with pytest.raises(ArtifactError, match="bad parameter name"):
        Params({"/objects/red:dz": value(0.3)}).save(tmp_path / "q")


def test_an_engine_that_lets_everything_roll_on_says_so() -> None:
    name = "/pairs/ball__support:rolling"
    only_simulated(Scene(), {name: 0.0}, {"friction"})
    only_simulated(Scene(), {name: 5e-4}, {"friction", "rolling"})
    with pytest.raises(Refused, match="not_simulated.*ball__support:rolling"):
        only_simulated(Scene(), {name: 5e-4}, {"friction"})


@pytest.mark.parametrize(("size", "count"), [([15, 25, 75], 4), ([20, 20, 60], 8), ([30, 30, 30.2], 24)])
def test_box_turns_map_the_box_onto_itself(size: list[float], count: int) -> None:
    turns = geom.box_turns(np.array(size))
    assert len(turns) == count
    for R in geom.quat_to_mat(turns):
        np.testing.assert_allclose(np.abs(R) @ size, size, rtol=0.02)
