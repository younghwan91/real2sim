import numpy as np

from real2sim.contract import geom


def random_quats(n: int) -> np.ndarray:
    q = np.random.default_rng(0).normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return np.where(q[:, :1] < 0, -q, q)


def test_quaternion_matrix_round_trip_including_half_turns() -> None:
    q = np.concatenate([random_quats(500), np.eye(4), [[0, 0.6, 0.8, 0], [1e-9, 1, 0, 0]]])
    back = geom.mat_to_quat(geom.quat_to_mat(q))
    assert geom.quat_angle(q, back).max() < 1e-7


def test_quat_mul_matches_matrix_product() -> None:
    a, b = random_quats(50), random_quats(100)[50:]
    np.testing.assert_allclose(
        geom.quat_to_mat(geom.quat_mul(a, b)), geom.quat_to_mat(a) @ geom.quat_to_mat(b), atol=1e-12
    )


def test_rotvec_round_trip_and_known_turn() -> None:
    v = np.array([[0, 0, 0], [0, 0, np.pi / 2], [1e-10, 0, 0], [0.3, -1.2, 0.7]])
    np.testing.assert_allclose(geom.quat_to_rotvec(geom.rotvec_to_quat(v)), v, atol=1e-12)
    np.testing.assert_allclose(geom.quat_to_mat(geom.rotvec_to_quat(v[1])) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_slerp_halfway() -> None:
    a, b = geom.rotvec_to_quat([0, 0, 0.2]), geom.rotvec_to_quat([0, 0, 1.0])
    np.testing.assert_allclose(geom.quat_to_rotvec(geom.slerp(a, b, np.array(0.5))), [0, 0, 0.6], atol=1e-12)


def test_look_at_puts_the_target_in_the_image_centre_and_up_is_up() -> None:
    K = np.array([[800.0, 0, 640], [0, 800, 360], [0, 0, 1]])
    T = geom.look_at([0, -2, 1], [0, 0, 0])
    uv, z = geom.project(np.array([[0, 0, 0], [0, 0, 0.1], [0.1, 0, 0]]), K, T)
    np.testing.assert_allclose(uv[0], [640, 360], atol=1e-9)
    assert uv[1, 1] < 360, "a higher point is higher in the image (smaller v)"
    assert uv[2, 0] > 640, "a point to the right is to the right"
    np.testing.assert_allclose(z[0], np.sqrt(5))
    behind, depth = geom.project(np.array([0, -4, 2]), K, T)
    assert np.isnan(behind).all() and depth < 0


def test_looking_straight_down_has_a_heading() -> None:
    T = geom.look_at([0, 0, 2], [0, 0, 0])
    np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3] @ [0, -1, 0], [0, 1, 0], atol=1e-12)


def test_distortion_matches_the_opencv_formula() -> None:
    dist = np.array([0.1, -0.05, 0.001, -0.002, 0.01])
    x, y = 0.3, -0.2
    r2 = x * x + y * y
    radial = 1 + 0.1 * r2 - 0.05 * r2**2 + 0.01 * r2**3
    want = [
        x * radial + 2 * 0.001 * x * y - 0.002 * (r2 + 2 * x * x),
        y * radial + 0.001 * (r2 + 2 * y * y) + 2 * -0.002 * x * y,
    ]
    np.testing.assert_allclose(geom.distort(np.array([x, y]), dist), want)


def test_far_points_do_not_fold_back_into_the_picture() -> None:
    dist, K = np.array([-0.3, 0, 0, 0, 0]), np.array([[500.0, 0, 320], [0, 500, 180], [0, 0, 1]])
    angle = np.radians([10, 30, 45, 47, 60, 80])
    points = np.stack([np.tan(angle), 0 * angle, 0 * angle + 1], -1)
    pixels, depth = geom.project(points, K, np.eye(4), dist)
    assert np.isfinite(pixels).all(-1).tolist() == [True, True, True, False, False, False]  # the curve turns at 46.5
    assert (np.diff(pixels[:3, 0]) > 0).all() and (depth == 1).all()
    assert np.isfinite(geom.project(points, K, np.eye(4), -dist)[0]).all()  # this one only grows


def test_srgb_round_trip() -> None:
    x = np.linspace(0, 1, 256, dtype=np.float32)
    np.testing.assert_allclose(geom.linear_to_srgb(geom.srgb_to_linear(x)), x, atol=1e-5)


def test_the_shortest_turn_from_up_to_a_direction() -> None:
    ways = np.random.default_rng(1).normal(size=(50, 3)) * [1, 1, 0.3]
    quat = geom.up_to(ways)
    np.testing.assert_allclose(
        geom.quat_to_mat(quat)[:, :, 2], ways / np.linalg.norm(ways, axis=1, keepdims=True), atol=1e-9
    )
    assert np.abs(quat[:, 3]).max() == 0, "no turn about the vertical"
    np.testing.assert_allclose(geom.up_to([0, 0, 2.0]), [1, 0, 0, 0])


def test_a_lens_is_undone_up_to_the_corners_of_the_picture():
    xy = np.stack(np.meshgrid(np.linspace(-0.96, 0.96, 9), np.linspace(-0.64, 0.64, 7)), -1)  # a lens of 19 mm
    for dist in ([-0.085, 0, 0, 0, 0], [-0.1, 0.02, 1e-3, -1e-3, 0]):
        np.testing.assert_allclose(geom.undistort(geom.distort(xy, dist), dist), xy, atol=1e-9)


def test_a_point_lies_over_the_table_or_beside_it():
    corners = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    points = np.array([[[0.0, 0.0, 5.0], [0.6, 0.6, 0.0]], [[-0.4, 0.4, 0.0], [0.0, -1.1, 0.0]]])
    assert geom.over(corners, points).tolist() == [[True, False], [True, False]]
    assert geom.over([], points).all(), "nobody has said where it ends"
