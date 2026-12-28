"""A thing of many thin parts, what it runs into, and how it crumples."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import (
    TYPES,
    Archive,
    ArtifactError,
    Axle,
    Course,
    Haze,
    Impact,
    Load,
    Obstacle,
    Part,
    Quantity,
    Refused,
    Skin,
    Stance,
    Structure,
    geom,
)  # fmt: skip


def cart() -> Structure:
    """A box of steel on two wheels: a plate, a brick on top of it, a triangle, and one wheel per axle, 0.3 m in radius."""
    plate = [[0, 0, 0.5], [-2, 0, 0.5], [-2, 1, 0.5], [0, 1, 0.5]]
    top = [[x, y, 0.8] for x, y, _ in plate]
    wheels = [[x + dx, 0, 0.3 + dz] for x in (-0.4, -1.6) for dx, dz in ((0.3, 0), (0, 0.3), (-0.3, 0), (0, -0.3))]
    sensor = [[-1, 0.5, 0.6]]
    return Structure(
        nodes=np.array([*plate, *top, *wheels, *sensor], np.float32),
        node_ids=np.arange(17) * 10 + 5,
        shells=np.array([[0, 1, 2, 3], [0, 1, 4, 4], [8, 9, 10, 11], [12, 13, 14, 15]], np.int32),
        shell_part=np.array([0, 0, 2, 3], np.int32),
        solids=np.array([[0, 1, 2, 3, 4, 5, 6, 7]], np.int32),
        solid_part=np.array([1], np.int32),
        parts=[
            Part(7, "plate", "paint", True, 0.001, 7890.0, 2.7e8, 15.8),
            Part(8, "brick", "engine", True, 0.0, 1000.0, None, 600.0),
            Part(9, "wheel", "wheel", True, 0.002, 7890.0, None, 2.0),
            Part(12, "wheel", "wheel", True, 0.002, 7890.0, None, 2.0),
        ],
        groups={"body": [0, 1], "wheels": [2, 3]},
        axles=[Axle([2], [-0.4, 0.0, 0.3]), Axle([3], [-1.6, 0.0, 0.3])],
        sensors={"middle": 16},
        source={"title": "a cart"},
    )


def wall(**change: object) -> Obstacle:
    return replace(Obstacle("wall", np.eye(4).tolist(), [0.5, 3.0, 2.0], 0.6), **change)


def told(**change: object) -> Impact:
    speed = Quantity(15.0, "m/s", 0.05, 0.0, 40.0, "measured", "a test")
    at = np.array([[1, 0, 0, 0.0], [0, 1, 0, 6.0], [0, 0, 1, 0], [0, 0, 0, 1]])
    impact = Impact(speed, at, wall(T_world=at.tolist()), [Load("dummy", 80.0, [-1.0, 0.4, 0.6])], 0.1)
    return replace(impact, **change)


def crash(**change: object) -> Course:
    car, t = cart(), np.array([-0.02, 0.0, 0.01, 0.02])
    x = np.stack([told().before(car, now) for now in t])
    x[2:] += np.array([0.05, 0.08])[:, None, None] * [1, 0, 0]
    course = Course(
        t=t, x0=x[0].astype(np.float32), move=Course.way(x, x[0]), strain=np.array([[0, 0, 0, 0], [255, 51, 0, 0]], np.uint8),
        t_strain=np.array([0.0, 0.02]), gone=np.array([np.inf, 0.015, np.inf, np.inf], np.float32),
        signals={"wall_force_x": np.array([[0, 1e-4], [0, 5e4]], np.float32), "accel:middle:x": np.zeros((2, 3), np.float32) + [0, 1, 2]},
        engine="mock@1", settings={"dt": 5e-7}, told=told().plain(),
    )  # fmt: skip
    return replace(course, **change)


def test_they_come_back_as_they_were_saved(tmp_path: Path) -> None:
    (tmp_path / "car.zip").write_bytes(b"PK")
    for given in (
        Archive(tmp_path / "car.zip", {"sha256": "a"}),
        cart(),
        told(change={"yield:body": 0.8}, touch_s=told().speed, stance=Stance([told().speed] * 2, [told().speed] * 2)),
        crash(),
        skin(),
    ):
        kind = type(given)
        again = kind.load(given.save(tmp_path / kind.TYPE))
        assert TYPES[kind.TYPE] is kind
        for name, value in vars(given).items():
            its = getattr(again, name)
            if isinstance(value, np.ndarray):
                assert its.dtype == value.dtype
                np.testing.assert_array_equal(its, value)
            elif name == "signals":
                assert all(np.array_equal(its[key], value[key]) for key in value) and set(its) == set(value)
            elif name != "file":
                assert its == value, name


def test_parts_are_found_by_group_and_by_name() -> None:
    car = cart()
    assert car.rows("body").tolist() == [0, 1]
    assert car.rows("wheel", "plate").tolist() == [0, 2, 3]
    with pytest.raises(KeyError, match="no group and no part is called 'hood'; the groups are body, wheels"):
        car.rows("body", "hood")


def test_what_can_be_seen_of_solids_is_their_outer_sides() -> None:
    """Two bricks side by side have ten of them, and what is written with eight nodes may be a wedge or a tetrahedron."""
    car = cart()
    assert np.bincount(car.faces()[1]).tolist() == [2, 6, 1, 1]
    assert len(car.faces([1])[0]) == 6
    bricks = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9, 10, 11]], np.int32)
    wedge, tetrahedron = np.array([[0, 1, 2, 3, 4, 4, 5, 5]], np.int32), np.array([[0, 1, 2, 3, 3, 3, 3, 3]], np.int32)
    for solids, squares, triangles in ((bricks, 10, 0), (wedge, 3, 2), (tetrahedron, 0, 4)):
        sides = replace(car, solids=solids, solid_part=np.zeros(len(solids), np.int32)).faces()[0][len(car.shells) :]
        three = sides[:, 2] == sides[:, 3]
        assert ((~three).sum(), three.sum()) == (squares, triangles)
        assert all(len(set(side)) == (3 if t else 4) for side, t in zip(sides.tolist(), three))


def test_it_rolls_until_the_first_touch() -> None:
    """The place where a wheel stands on the floor does not slide, and a full turn brings it back to its shape."""
    car, impact, around = cart(), told(), 2 * np.pi * 0.3
    np.testing.assert_allclose(car.turned([0, 0]), car.nodes)
    np.testing.assert_allclose(car.turned([2 * np.pi, 0]), car.nodes, atol=1e-6)
    touch = impact.before(car, 0.0)
    np.testing.assert_allclose(touch, car.nodes + [0, 6, 0], atol=1e-6)
    np.testing.assert_allclose(impact.before(car, 0.3), touch)  # what comes after the touch is the engine's to say
    earlier = impact.before(car, -1e-5)
    np.testing.assert_allclose(earlier[11], touch[11], atol=1e-7)  # the lowest node of the front wheel
    np.testing.assert_allclose(touch[9] - earlier[9], [2 * 15e-5, 0, 0], atol=1e-7)  # the highest one
    np.testing.assert_allclose(impact.before(car, -around / 15), touch - [around, 0, 0], atol=1e-6)


def test_it_stands_as_it_was_measured() -> None:
    """Nose up by 0.05 / 1.2: the body is lower in the rear, the wheels are higher in it, and no tyre goes into the floor."""
    car, tilt = cart(), np.arctan(0.05 / 1.2)
    sink, flat = (
        [Quantity(x, "m", 0.003, 0, 0.1, "measured", "a test") for x in pair] for pair in ((0.0, 0.05), (0.0, 0.02))
    )
    at = np.eye(4)
    at[:3, :3] = geom.quat_to_mat(geom.rotvec_to_quat([0, -tilt, 0]))
    at[2, 3] = 0.4 * np.sin(tilt)
    impact = told(T_world_car=at, stance=Stance(sink, flat))
    touch, earlier = impact.before(car, 0.0), impact.before(car, -0.01)
    front, rear = touch[8:12], touch[12:16]
    assert front[:, 2].min() == pytest.approx(0, abs=1e-3) and front[1, 2] == pytest.approx(0.6, abs=1e-3)
    assert rear[1, 2] == pytest.approx(0.6 - 0.02, abs=1e-3) and rear[:, 2].min() == 0
    np.testing.assert_allclose(
        earlier[:8], touch[:8] - [0.15, 0, 0], atol=1e-9
    )  # along the floor and not along its nose


def test_it_may_come_askew() -> None:
    """Turned by a quarter in the world and going 7 degrees to its left: its wheels roll with the share of the way that goes ahead."""
    car, seven = cart(), np.deg2rad(7)
    quarter = geom.pose_to_mat([1.0, 2.0, 0.0], geom.rotvec_to_quat([0, 0, np.pi / 2]))
    impact = told(T_world_car=quarter, askew=seven)
    np.testing.assert_allclose(impact.ahead(), [-np.sin(seven), np.cos(seven), 0])
    touch, earlier = impact.before(car, 0.0), impact.before(car, -0.01)
    np.testing.assert_allclose(earlier[:8], touch[:8] - 0.15 * impact.ahead(), atol=1e-9)
    around = 2 * np.pi * 0.3 / np.cos(seven) / 15
    np.testing.assert_allclose(impact.before(car, -around), touch - 15 * around * impact.ahead(), atol=1e-6)
    course = Course(np.array([0.0, 0.01]), touch.astype(np.float32), np.zeros((2, *touch.shape), np.int16))
    run_up = course.with_run_up(car, impact, np.array([-0.01]))
    np.testing.assert_allclose(run_up.nodes(-0.01), earlier, atol=2e-4)


def test_it_may_be_carried() -> None:
    """On a platform that is towed no wheel turns before the touch, neither here nor in the run-up of an engine's course."""
    car, impact = cart(), told(comes="carried", askew=np.deg2rad(-7))
    touch, way = impact.before(car, 0.0), 0.15 * impact.ahead()
    np.testing.assert_allclose(impact.before(car, -0.01), touch - way, atol=1e-9)
    assert impact.rolled(car, 15.0) == [0, 0] and told().rolled(car, 15.0) == pytest.approx([50, 50])
    pressed = touch + np.where(np.arange(len(touch)) == 11, 0.004, 0)[:, None]  # a tyre as an engine flattens it
    course = Course(np.array([0.0, 0.01]), pressed.astype(np.float32), np.zeros((2, *touch.shape), np.int16))
    np.testing.assert_allclose(
        course.with_run_up(car, impact, np.array([-0.01])).nodes(-0.01), pressed - way, atol=1.1e-4
    )


def test_the_film_has_a_clock_of_its_own() -> None:
    touch = Quantity(0.5, "s", 0.001, 0.0, 1.0, "truth", "a test")
    np.testing.assert_allclose(told(touch_s=touch).since(np.array([0.0, 0.6])), [-0.5, 0.1])
    with pytest.raises(ValueError, match="never filmed"):
        told().since(0.0)


def test_how_much_of_the_car_has_the_obstacle_ahead() -> None:
    car, impact = cart(), told()
    assert impact.obstacle.overlap(car, impact.T_world_car) == 1.0
    beside = np.array(impact.T_world_car)
    beside[1, 3] += 0.5 + 0.25  # the car is 1 m wide, from 0 to 1 m on its left
    half = wall(T_world=beside.tolist(), size_m=[0.5, 1.0, 2.0])
    assert half.overlap(car, impact.T_world_car) == pytest.approx(0.75)
    pole = replace(half, kind="pole", size_m=[0.254, 2.0])
    assert pole.overlap(car, impact.T_world_car) == pytest.approx(0.254)


def test_an_experiment_changes_the_parts_of_a_group() -> None:
    made = told(change={"thickness:body": 1.2, "yield:plate": 0.8, "yield:body": 0.5}).factors(cart())
    np.testing.assert_allclose(made["thickness"], [1.2, 1.2, 1, 1])
    np.testing.assert_allclose(made["yield"], [0.4, 0.5, 1, 1])


def test_a_course_knows_every_node_at_any_time() -> None:
    course = crash()
    np.testing.assert_allclose(course.nodes(0.005)[16], [-1 + 0.025, 6.5, 0.6], atol=1e-4)
    np.testing.assert_allclose(course.nodes(np.array([0.0, 9.0]), rows=np.array([16]))[:, 0, 0], [-1, -0.92], atol=1e-4)
    np.testing.assert_allclose(course.nodes(-0.03)[16, 0], -1 - 15 * 0.03, atol=1e-4)  # as in the first step
    np.testing.assert_allclose(course.strained(0.01), [0.5, 0.1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(course.strained(-1.0), 0)
    assert course.made_up and not crash(engine="courant@1").made_up


def test_motion_is_stored_as_what_changes_from_step_to_step(tmp_path: Path) -> None:
    """It takes a fraction of the space, every number comes back, and a file from before that still reads."""
    t = np.arange(200) / 1000
    way = np.rint(150 * np.arange(200)[:, None, None] + np.random.default_rng(0).uniform(0, 1e4, (1, 500, 3)))
    move = ((way - way[0]) % 2**16).astype(np.uint16).astype(np.int16)
    course = Course(
        t, np.zeros((500, 3), np.float32), move, np.zeros((1, 1), np.uint8), t[:1], np.zeros(1), engine="mock@1"
    )
    np.testing.assert_array_equal(Course.load(course.save(tmp_path / "course")).move, move)
    with np.load(tmp_path / "course" / "arrays.npz") as packed:
        assert "move" not in packed.files and np.abs(packed["move.steps"][2:]).max() == 0
    np.savez(
        tmp_path / "course" / "arrays.npz",
        **{n: getattr(course, n) for n in ("gone", "move", "strain", "t", "t_strain", "x0")},
    )
    header = tmp_path / "course" / "course.json"
    header.write_text(header.read_text().replace("move.steps", "move"))
    np.testing.assert_array_equal(Course.load(tmp_path / "course").move, move)


def test_an_engine_that_begins_shortly_before_the_touch_gets_a_run_up() -> None:
    """Its car stands a little otherwise than the filmed one. The rows before its first one join it without a jump, and the wheels turn about
    where it has them."""
    car, impact, t = cart(), told(), np.array([-0.001, 0.0, 0.02])
    sits = car.nodes + [0, 6, 0]
    sits[8:16] += [0.004, 0, 0.011]
    x = np.stack([sits + [15 * min(now, 0.005), 0, 0] for now in t])
    began = replace(crash(), t=t, x0=x[0].astype(np.float32), move=Course.way(x, x[0]))
    around = 2 * np.pi * 0.3 / 15
    whole = began.with_run_up(car, impact, np.array([-0.001 - around, -0.0011]))
    np.testing.assert_allclose(whole.t, [-0.001 - around, -0.0011, *t])
    np.testing.assert_allclose(whole.nodes(whole.t[2:]), began.nodes(t), atol=1.1e-4)
    np.testing.assert_allclose(whole.nodes(whole.t[0]), x[0] - [2 * np.pi * 0.3, 0, 0], atol=1.1e-4)  # one turn earlier
    step = whole.nodes(-0.001) - whole.nodes(-0.0011)
    np.testing.assert_allclose(step[[0, 9, 11]], [[0.0015, 0, 0], [0.003, 0, 0], [0, 0, 0]], atol=1.1e-4)
    assert whole.problems() == [] and whole.signals is began.signals
    assert began.with_run_up(car, impact, np.arange(-0.0005, began.t[0], 1e-3)) is began  # it is early enough


def elsewhere() -> tuple[np.ndarray, Impact]:
    """The world of another camera, and how it is turned: there the car drives another way over the floor, 3 cm beside, with its nose up, towards
    a wall that leans."""
    way = geom.quat_to_mat(geom.rotvec_to_quat([0, 0, 0.3]))
    leans = geom.pose_to_mat(
        way @ [2.0, 5.97, 0.0], geom.mat_to_quat(way @ geom.quat_to_mat(geom.rotvec_to_quat([0, 0.0084, 0])))
    )
    car = geom.pose_to_mat(
        way @ [1.99, 6.0, 0.0], geom.mat_to_quat(way @ geom.quat_to_mat(geom.rotvec_to_quat([0, -0.01, 0])))
    )
    return way, told(T_world_car=car, obstacle=wall(T_world=leans.tolist()))


def test_a_course_moves_into_the_world_of_another_camera() -> None:
    """It is turned and shifted, and stays upright and on the floor."""
    course, (way, meant) = crash(), elsewhere()
    moved = course.into(meant)
    assert np.abs(meant.obstacle.depth(moved.nodes(0.0)).max()) < 1e-4, "it reaches the wall at the first touch"
    turned = [way @ x for x in (course.nodes(0.0) - course.nodes(0.0)[0])]
    np.testing.assert_allclose(moved.nodes(0.0) - moved.nodes(0.0)[0], turned, atol=2e-4)
    np.testing.assert_allclose(
        moved.nodes(0.013) - moved.nodes(0.0), (course.nodes(0.013) - course.nodes(0.0)) @ way.T, atol=2e-4
    )
    np.testing.assert_allclose(moved.nodes(0.0)[:, 2], course.nodes(0.0)[:, 2], atol=1e-4)
    np.testing.assert_allclose(
        moved.nodes(0.0) @ way[:, 1], course.nodes(0.0)[:, 1], atol=2e-4
    )  # where the filmed car drives
    np.testing.assert_allclose(course.into(told()).nodes(0.013), course.nodes(0.013), atol=2e-4)


@pytest.mark.parametrize(("off", "said"), [([0.3, 0, 0], "30 cm"), ([0, 9.0, 0], "inf cm")])
def test_a_course_that_does_not_reach_its_own_obstacle_is_refused(off: list[float], said: str) -> None:
    """Its engine was told another impact than it says, and nobody knows where it belongs."""
    at = told(obstacle=wall(T_world=geom.pose_to_mat([off[0], 6.0 + off[1], 0.0], [1, 0, 0, 0]).tolist()))
    with pytest.raises(Refused, match=f"not_at_touch: .* {said}"):
        crash(told=at.plain()).into(told())
    aside = told(obstacle=wall(T_world=geom.pose_to_mat([0, 15.0, 0], [1, 0, 0, 0]).tolist()))
    with pytest.raises(Refused, match="passes_by"):
        crash().into(aside)
    with pytest.raises(ValueError, match="does not say what its engine was told"):
        crash(told={}).into(told())


def test_who_rides_in_the_car_moves_as_it_does() -> None:
    """Somebody in it has a course of its own, and the wall is far ahead of that."""
    car, (_, meant) = crash(), elsewhere()
    ride = replace(car, x0=car.x0[12:16], move=car.move[:, 12:16])
    moved = ride.into(meant, within=car)
    np.testing.assert_allclose(moved.nodes(0.013), car.into(meant).nodes(0.013)[12:16], atol=1e-6)


def test_how_deep_a_point_is_in_an_obstacle() -> None:
    at = geom.pose_to_mat([2.0, 1.0, 0.0], geom.rotvec_to_quat([0, 0, np.pi / 2])).tolist()
    points = np.array([[2.0, 0.9, 0.5], [2.0, 1.2, 0.5], [2.2, 1.2, 0.5], [0.4, 1.2, 0.5]])
    np.testing.assert_allclose(wall(T_world=at).depth(points), [-0.1, 0.2, 0.2, -np.inf])
    pole = Obstacle("pole", at, [0.5, 2.0], 0.6)
    np.testing.assert_allclose(pole.depth(points), [-0.1, 0.2, 0.2 - (0.25 - np.sqrt(0.25**2 - 0.2**2)), -np.inf])


def test_what_flies_far_stays_at_the_end_of_the_scale() -> None:
    assert Course.way(np.array([[9.0, -9.0, 0.00012]]), np.zeros((1, 3))).tolist() == [[32767, -32767, 1]]


def skin(**change: object) -> Skin:
    """The plate of the cart, as two triangles."""
    one = np.zeros((4, 2), np.float32) + [1, 0]
    made = Skin(
        rest=cart().nodes[:4], faces=np.array([[0, 1, 2], [0, 2, 3]], np.int32), uv=np.zeros((4, 2), np.float32),
        group=np.array([0, 0], np.int16), groups=["plate"], element=np.array([0, -1], np.int32), on=np.array([[0, 1], [1, 0], [2, 0], [3, 0]], np.int32),
        shares=one.astype(np.float32), since=np.full(2, -np.inf, np.float32), until=np.full(2, np.inf, np.float32),
        stiff=np.full(4, -1, np.int16),
    )  # fmt: skip
    return replace(made, **change)


@pytest.mark.parametrize(
    ("given", "said"),
    [
        (lambda: replace(cart(), node_ids=np.zeros(17, int)), "node_ids must increase"),
        (lambda: replace(cart(), sensors={}), "1 nodes belong to no element and to no sensor"),
        (lambda: replace(cart(), sensors={"C.G.": 16}), "sensor 'C.G.' must be a plain word"),
        (lambda: replace(cart(), shells=cart().shells + 20), "shells must be numbers from 0 to 16"),
        (lambda: replace(cart(), shell_part=np.array([0, 0, 2, 2])), "part wheel has no element"),
        (lambda: replace(cart(), groups={"doors": [9]}), "doors must list rows of parts"),
        (lambda: replace(cart(), axles=[Axle([2], [0.0, 0.0, 0.0])]), "an axle needs a place"),
        (lambda: replace(cart(), parts=[replace(cart().parts[0], look="gold"), *cart().parts[1:]]), "look is 'gold'"),
        (lambda: told(obstacle=None), "needs a speed and an obstacle"),
        (lambda: told(obstacle=wall(size_m=[1.0, 2.0])), "a wall of"),
        (lambda: told(stance=Stance([told().speed], [])), "stance needs both numbers for every axle"),
        (lambda: told(T_world_car=np.eye(4) * 2), "T_world_car is no rigid transform"),
        (lambda: told(askew=7.0), "askew is an angle in radians"),
        (lambda: told(comes="flying"), "comes is 'flying'"),
        (lambda: told(load=[Load("dummy", 0.0, [0, 0, 0])]), "load dummy: 0.0 kg"),
        (lambda: told(change={"colour:body": 2.0}), "change 'colour:body'"),
        (lambda: crash(t=np.array([0.01, 0.02, 0.03, 0.04])), "0 is the first touch"),
        (lambda: crash(move=crash().move + np.int16(1)), "move must be int16 and begin with 0"),
        (lambda: crash(gone=np.full(4, np.nan, np.float32)), "gone must be a time or inf"),
        (lambda: crash(strain=np.zeros((2, 3), np.uint8)), "strain has shape"),
        (lambda: crash(signals={"noise": np.zeros((2, 2))}), "unknown signal 'noise'"),
        (lambda: crash(signals={"wall_force_x": np.zeros((2, 2))}), "the clock of signals/wall_force_x must increase"),
        (lambda: crash(engine="mock"), "engine must be name@version"),
        (lambda: skin(shares=np.ones((4, 2), np.float32)), "every row of shares must add up to 1"),
        (lambda: skin(until=np.full(2, -np.inf, np.float32)), "goes before it comes"),
        (lambda: skin(groups=["Plate"]), "bad group 'Plate'"),
    ],
)  # fmt: skip
def test_what_a_reader_could_misread_is_refused(tmp_path: Path, given, said: str) -> None:
    with pytest.raises(ArtifactError, match=said):
        given().save(tmp_path)


def test_haze_lies_in_its_box_and_between_its_times(tmp_path: Path) -> None:
    light = np.zeros((2, 4, 6, 4), np.float16)
    light[1] = [0.2, 0.3, 0.4, 0.5]
    haze = Haze(
        t=np.array([0.010, 0.030]),
        light=light,
        box=[10, 20, 40, 40],
        source={"about": "how much smoke is in it is a guess"},
    )
    haze = Haze.load(haze.save(tmp_path / "haze"))
    half = haze.at(0.020, (60, 50))
    assert half.shape == (50, 60, 4) and half.dtype == np.float32
    np.testing.assert_allclose(half[30, 25], [0.1, 0.15, 0.2, 0.25], atol=1e-3)
    assert half[:20].max() == half[40:].max() == half[:, :10].max() == half[:, 40:].max() == 0
    assert haze.at(0.009, (60, 50)).max() == 0
    np.testing.assert_allclose(haze.at(0.5, (60, 50))[30, 25], light[1, 0, 0], atol=1e-3)


def test_haze_that_makes_no_sense_is_not_stored(tmp_path: Path) -> None:
    right = Haze(t=np.array([0.01, 0.03]), light=np.zeros((2, 4, 6, 4), np.float16), box=[10, 20, 40, 40])
    for wrong, said in ((replace(right, box=[40, 20, 10, 40]), "box"), (replace(right, light=right.light + 2), "cover"),
                        (replace(right, t=right.t[:1]), "light has shape")):  # fmt: skip
        with pytest.raises(ArtifactError, match=said):
            wrong.save(tmp_path / "wrong")
