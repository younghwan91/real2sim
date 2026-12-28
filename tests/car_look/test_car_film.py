"""Pictures for stickers and wheels, read off the film."""

import cv2
import numpy as np
from test_car_draft import draft

from real2sim.car.look import film
from real2sim.car.look.draft import disc
from real2sim.contract import Camera, geom


def ground(shape):
    """A picture with letters' edges in every direction: bars, a ring and a slanted line, white to black."""
    v, u = np.mgrid[: shape[0], : shape[1]] / np.array(shape)[:, None, None]
    ink = (
        ((u > 0.1) & (u < 0.2))
        | (np.abs(np.hypot((u - 0.5) * 2, v - 0.5) - 0.3) < 0.06)
        | (np.abs(u - 0.9 + 0.2 * v) < 0.02)
    )
    return np.where(ink[..., None], 0.05, [0.5, 0.7, 0.8]).astype(np.float32)


def test_every_texel_knows_its_place_on_the_car():
    _, made = draft()
    its = made.cut(made.of_group("paint"), *disc([0.08, 0.06, 0], 0.04, along=2))
    made.dress(its, "target", lambda x: (x[:, :2] - [0.04, 0.02]) / 0.08)
    skin = made.skin()
    shown = film.chart(skin, ["target"], (64, 64))
    v, u = np.nonzero(shown.triangle >= 0)
    place = np.einsum("nk,nkj->nj", shown.shares[v, u], skin.rest[skin.faces[shown.triangle[v, u]]])
    want = np.stack([(u + 0.5) / 64, 1 - (v + 0.5) / 64], 1) * 0.08 + [0.04, 0.02]
    assert np.abs(place[:, :2] - want).max() < 1e-4
    away = np.hypot((np.arange(64) + 0.5) / 64 - 0.5, 0.0)
    assert abs((shown.triangle >= 0).mean() / (np.pi / 4) - 1) < 0.03 and away.max() < 0.5


def test_a_blurred_picture_gets_its_edges_back():
    """The camera will blur it once more when the car is drawn: then it has to look as it did."""
    sharp = ground((90, 300))
    kernels = film.blur_of(way=10.0, sigma=1.7, pixel=2.0)
    blur = lambda x: cv2.sepFilter2D(x, -1, *kernels, borderType=cv2.BORDER_REPLICATE)
    back = film.sharpened(blur(sharp), *kernels, most=1.0)
    assert np.abs(blur(back) - blur(sharp)).max() < 0.03
    assert np.abs(back - sharp).mean() < 0.8 * np.abs(blur(sharp) - sharp).mean()
    assert back.min() >= 0


def test_a_sticker_is_read_from_a_film_of_a_car_on_its_way():
    """A label on a bent sheet passes a camera; every picture is smeared by the way of the car and has noise of its own."""
    _, made = draft(lambda x, y: 0.5 * x * x)
    its = made.cut(
        made.of_group("paint"), lambda x: np.abs(x[:, 0] - 0.08) - 0.06, lambda x: np.abs(x[:, 1] - 0.06) - 0.018
    )
    made.dress(its, "label", lambda x: (x[:, :2] - [0.02, 0.042]) / [0.12, 0.036])
    skin = made.skin()
    camera = Camera(size=(640, 480), K=np.array([[2400.0, 0, 320], [0, 2400, 240], [0, 0, 1]]), t=np.arange(2.0),
                    T_world_cam=geom.look_at(np.array([0.12, 0.05, 2.0]), np.array([0.12, 0.06, 0.0]), up=(0, 1, 0)))  # fmt: skip
    truth = ground((72, 240))
    shown = film.chart(skin, ["label"], (72, 240))
    places = shown.places(skin.rest[skin.faces].astype(float))
    noise, vertices, pictures = np.random.default_rng(0), [], []
    for way in np.arange(12) * 0.0061:
        smeared = []
        for early in np.linspace(-0.0025, 0.0025, 11):  # 5 mm on the car while the shutter is open: 6 px
            at, _ = camera.project(places + [way + early, 0, 0])
            corners = cv2.getPerspectiveTransform(np.float32([[0, 0], [240, 0], [240, 72], [0, 72]]),
                                                  np.float32([at[k] for k in _corners(shown)]))  # fmt: skip
            smeared.append(
                cv2.warpPerspective(truth, corners, camera.size, flags=cv2.INTER_AREA, borderValue=(0.2, 0.02, 0.02))
            )
        pictures.append((np.mean(smeared, 0) + noise.normal(0, 0.02, (480, 640, 3))).astype(np.float32))
        vertices.append(skin.rest + np.float32([way, 0, 0]))
    rows = film.stickers(skin, "sticker_label" if "sticker_label" in skin.groups else "label")
    assert len(rows) == 1
    mean = film.joined(film.laid_flat(skin, rows[0], (72, 240), vertices, camera, pictures))
    texel = 0.12 / 240
    back = film.sharpened(mean, *film.blur_of(0.005 / texel, 0.3 * 2.0 / 2400 / texel, 2.0 / 2400 / texel), most=1.0)
    inner = back[film.MARGIN : -film.MARGIN, film.MARGIN : -film.MARGIN]
    assert np.corrcoef(inner[4:-4, 4:-4].ravel(), truth[4:-4, 4:-4].ravel())[0, 1] > 0.93
    assert np.corrcoef(mean[film.MARGIN : -film.MARGIN, film.MARGIN : -film.MARGIN].ravel(), truth.ravel())[0, 1] < 0.9


def _corners(shown):
    """Rows of `Chart.places` that lie in the four corners of the picture."""
    number = np.full(shown.triangle.shape, -1)
    number[shown.triangle >= 0] = np.arange((shown.triangle >= 0).sum())
    return [number[0, 0], number[0, -1], number[-1, -1], number[-1, 0]]


def test_stickers_with_one_picture_are_told_apart_and_a_gap_does_not_split_one():
    _, made = draft()
    for middle in ([0.04, 0.05, 0], [0.12, 0.05, 0]):
        its = made.cut(made.of_group("paint"), *disc(middle, 0.03, along=2))
        made.dress(its, "target", lambda x, m=middle: (x[:, :2] - np.array(m[:2])) / 0.06 + 0.5)
    made.drop(made.cut(made.of_group("target"), lambda x: np.abs(x[:, 0] - 0.05) - 0.002))
    found = film.stickers(made.skin(), "target")
    assert len(found) == 2
    middles = sorted(made.skin().rest[rows][:, 0].mean() for rows in found)
    assert abs(middles[0] - 0.04) < 0.004 and abs(middles[1] - 0.12) < 0.004
