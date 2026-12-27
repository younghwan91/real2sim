import dataclasses

import cv2
import numpy as np
import pytest

from real2sim.contract import Frames, Refused, Report, call, media
from real2sim.evaluate import motion as see
from real2sim.evaluate import soft, versions
from real2sim.evaluate.modules import look
from real2sim.evaluate.picture import table
from real2sim.synth.truth import Truth

FINE = 8  # samples per pixel and direction of the painted truth
HEIGHT, WIDTH = 90, 36


def outline(
    lens: tuple[float, float], beside: float, slant: float, dim: float, seed: int, gap: float = 0
) -> np.ndarray:
    """A dark block before wood as a camera sees it: `lens` is the sigma in px of its blur, for brightness and for
    colour. Painted finely, so that the blur is that of a real lens and not of the code under test."""
    y, x = ((np.mgrid[: HEIGHT * FINE, : WIDTH * FINE] + 0.5) / FINE).astype(np.float32)
    at = WIDTH / 2 + beside + slant * (y / HEIGHT - 0.5)
    grain = cv2.GaussianBlur(np.random.default_rng(1).normal(size=x.shape), (0, 0), 2 * FINE)
    wood = np.array([190, 160, 120]) + (4 * grain / grain.std())[..., None]
    picture = np.where((x > at)[..., None], np.array([150, 60, 50]) * dim, wood)
    picture[np.abs(x - at - 0.8) < 0.6] += 25  # light on the rounded corner
    picture[np.abs(x - at + 2.5) < 1.5] -= gap
    grey, colour = (
        cv2.GaussianBlur(p, (0, 0), sigma * FINE).reshape(p.shape)
        for p, sigma in zip(soft.split(picture), lens, strict=True)
    )
    red, blue = (grey[..., 0] + colour[..., c] * 2 * (1 - soft.GREY[k]) for c, k in ((1, 0), (0, 2)))
    green = (grey[..., 0] - soft.GREY[0] * red - soft.GREY[2] * blue) / soft.GREY[1]
    seen = np.stack([red, green, blue], -1).reshape(HEIGHT, FINE, WIDTH, FINE, 3).mean((1, 3))
    return np.round(seen + np.random.default_rng(seed).normal(0, 0.3, seen.shape))  # the noise of 12 frames' median


def strip(slant: float) -> soft.Strip:
    y, x = np.mgrid[:HEIGHT, :WIDTH].reshape(2, -1)
    normal = np.array([HEIGHT, -slant]) / np.hypot(HEIGHT, slant)
    along = (y + 0.5) / HEIGHT
    inside = (x + 0.5 - WIDTH / 2 - slant * (along - 0.5)) * normal[0]
    use = (np.abs(inside) < 8) & (np.abs(along - 0.5) < 0.38)
    return soft.Strip(y[use], x[use], along[use], inside[use], normal, np.zeros(use.sum()))


def read_back(grey: float, colour: float, spoiled: int = 0) -> list[tuple[float, float] | None]:
    """What is found, in px², when the second picture is so many px softer, its block lies aside and is brighter or
    darker. So many of the five outlines have a dark gap beside them in the second picture alone."""
    found, lens = [], 0.5
    for k, (beside, slant, dim) in enumerate(
        [(0, 2, 1), (0.4, 5, 0.8), (-0.7, -3, 1.2), (0.25, 8, 0.9), (0.6, -6, 1.1)]
    ):
        sharp = outline((lens, lens), 0, slant, 1, seed=2 * k)
        softer = np.hypot(lens, grey), np.hypot(lens, colour)
        other = outline(softer, beside, slant, dim, seed=2 * k + 1, gap=60 if k < spoiled else 0)
        parts = zip(soft.split(sharp), soft.split(other), strict=True)
        found.append([soft.needed(a, b, strip(slant)) for a, b in parts])
    return [soft.together([each[part] for each in found]) for part in (0, 1)]


@pytest.mark.parametrize("known", [(0.3, 1.0), (0.6, 0.3), (1.2, 0.6)])
def test_a_known_blur_is_read_back_within_a_tenth_of_a_pixel(known: tuple[float, float]) -> None:
    assert [soft.pixels(blur) for blur, _ in read_back(*known)] == pytest.approx(known, abs=0.1)


def test_no_blur_is_read_as_far_less_than_the_limit() -> None:
    found = read_back(0, 0)  # in px²: near zero the root makes small errors look large
    assert max(abs(blur) for blur, _ in found) < 0.25 * 0.3**2


def test_a_gap_that_one_picture_has_beside_it_does_not_pass_for_blur() -> None:
    blur, error = read_back(0.6, 0.6, spoiled=2)[0]
    assert soft.pixels(blur) == pytest.approx(0.6, abs=0.1) and error < 0.1
    assert read_back(0.6, 0.6, spoiled=3)[0] is None  # their median would say 0.0


def test_an_outline_counts_by_how_well_a_blur_explains_it() -> None:
    good, bad = [(0.2, 0.05), (0.21, 0.04), (0.22, 0.1)], [(-9.0, 0.7), (-8.0, 0.8), (-7.0, 0.9), (-2.0, 0.6)]
    assert soft.together(good + bad)[0] == pytest.approx(0.2, abs=0.02)
    assert soft.together(good[:2] + bad) is None


def test_the_picture_that_is_too_sharp_is_named_by_the_sign() -> None:
    sharp, smooth = (soft.split(outline((lens, lens), 0, 3, 1, seed))[0] for seed, lens in enumerate((0.5, 1.0)))
    assert soft.needed(sharp, smooth, strip(3))[0] == pytest.approx(0.75, abs=0.1)
    assert soft.needed(smooth, sharp, strip(3))[0] == pytest.approx(-0.75, abs=0.1)


# --- the module, on the drawn truth ----------------------------------------------------------------


@pytest.fixture
def inputs(truth_domino: Truth) -> dict:
    return {name: truth_domino.dir(name) for name in ("clip", "masks", "camera", "assets", "poses", "rollout")}


def drawn(truth: Truth, folder, which: list[int], change=lambda picture, frame: picture):
    """A drawing of a few frames: the true one, with something changed."""
    (folder / "images").mkdir(parents=True)
    frames = truth.load("frames")
    for k, frame in enumerate(which):
        picture = change(frames.read(frame, frame + 1)[0].astype(np.float32), frame)
        media.write_image(folder / "images" / f"{k:06d}.png", np.clip(np.round(picture), 0, 255).astype(np.uint8))
    return Frames(folder / "images", frames.size, frames.t[which], "preview", renderer="test@1").save(folder / "frames")


def test_the_true_drawing_is_told_from_the_film_by_nothing(inputs: dict, truth_domino: Truth, tmp_path) -> None:
    report = Report.load(
        call(look, inputs | {"frames": truth_domino.dir("frames")}, tmp_path / "out").outputs["report"]
    )
    seen = report.metrics
    # The blur is the root of a variance that is known to 0.08 px² on a picture this small: 0.05, 0.22 and 0.31 were read on three
    # computers for this one drawing. So a film of this size cannot be judged by the gate's 0.3; here the noise is the bar.
    assert seen["edge_sigma_off_px"] < 0.4 and seen["background_blur_off_share"] < 0.02
    assert seen["table_light_off"] < 0.02 and seen["top_front_off"] < 0.003 and seen["driver_off_share"] < 0.01
    assert seen["still_identical_share"] > 0.9 and "areas_worse" not in seen
    assert seen["drawn/exposure_frames"] == pytest.approx(0.45, rel=0.15)
    assert seen["drawn/readout_frames"] == pytest.approx(0.90, abs=0.15)


def test_a_blur_put_on_the_drawing_is_the_number_of_the_outlines(inputs: dict, truth_domino: Truth, tmp_path) -> None:
    def blurred(picture: np.ndarray, frame: int) -> np.ndarray:
        return cv2.GaussianBlur(picture, (0, 0), 0.9)

    frames = drawn(truth_domino, tmp_path, list(range(8)), blurred)
    seen = Report.load(call(look, inputs | {"frames": frames}, tmp_path / "out").outputs["report"]).metrics
    per_px = 1280 / truth_domino.load("camera").size[0]  # the limits hold for a picture 1280 wide
    assert seen["edge_sigma_off_px"] / per_px == pytest.approx(0.9, abs=0.1)
    assert seen["table_light_off"] is None and seen["drawn/exposure_frames"] is None  # these pictures do not show it


def test_each_line_is_broken_by_its_own_fault(inputs: dict, truth_domino: Truth, tmp_path) -> None:
    """A plate that went through the lens twice, noise that changes from frame to frame, no driver, thinner shadows."""
    masks, support = truth_domino.load("masks"), table(truth_domino.load("camera"), truth_domino.load("assets"))
    frames, still = truth_domino.load("frames"), [*range(8), *range(52, 60)]

    def spoil(picture: np.ndarray, frame: int) -> np.ndarray:
        things, driver = (np.any([masks.mask(b)[frame] for b in masks.ids(role)], 0) for role in ("dynamic", "driver"))
        behind = frames.read(30, 31)[0].astype(np.float32)  # the driver has gone on by then
        picture = np.where(driver[..., None], behind, picture)
        if frame < 10:
            near = cv2.distanceTransform((~things).astype(np.uint8), cv2.DIST_L2, 5) < 40
            picture[near & support & ~things] *= 1.1
        picture = np.where(things[..., None], picture, cv2.GaussianBlur(picture, (0, 0), 0.8))
        return picture + np.random.default_rng(frame).normal(0, 2, picture.shape)

    drawing = drawn(truth_domino, tmp_path, still, spoil)
    seen = Report.load(call(look, inputs | {"frames": drawing}, tmp_path / "out").outputs["report"]).metrics
    assert seen["background_blur_off_share"] > 0.06 and seen["still_identical_share"] < 0.9
    assert seen["driver_off_share"] > 0.025 and seen["table_light_near_off"] > 0.05
    assert seen["top_front_off"] < 0.008  # the things themselves are whole


# --- an earlier drawing beside it ------------------------------------------------------------------


@pytest.fixture
def spoiled(truth_domino: Truth):
    """The true picture with thinner shadows, a pale patch on the front of pink, or a green driver."""
    masks, camera = truth_domino.load("masks"), truth_domino.load("camera")
    support = table(camera, truth_domino.load("assets"))

    def spoil(*faults: str):
        def change(picture: np.ndarray, frame: int) -> np.ndarray:
            things = np.any([masks.mask(body)[frame] for body in masks.ids("dynamic")], 0)
            driver = np.any([masks.mask(body)[frame] for body in masks.ids("driver")], 0)
            if "shadow" in faults:
                near = cv2.distanceTransform((~things).astype(np.uint8), cv2.DIST_L2, 5) < 20
                picture[near & support & ~things & ~driver] *= 1.12
            if "patch" in faults:
                y, x = (int(v.mean()) for v in np.nonzero(masks.mask("pink")[frame]))
                patch = np.zeros(things.shape, bool)
                patch[y - 4 : y + 5, x - 4 : x + 5] = True
                picture[patch & masks.mask("pink")[frame]] += (0, 45, 45)
            if "tape" in faults:
                picture[driver] += (-12, 14, -12)
            return picture

        return change

    return spoil


TIMES = {"start": [0, 5], "motion": [24, 30], "end": [54, 58]}
NAMES = {"shadow": "table around the things", "patch": "inside pink", "tape": "driver and what holds it"}


def compared(truth: Truth, old, new) -> tuple[dict, list[str]]:
    """The film beside two drawings, each the true one with something changed."""
    clip, frames = truth.load("clip"), truth.load("frames")

    def reader(change):
        return lambda which: np.stack([change(frames.read(f, f + 1)[0].astype(np.float32), f) for f in which])

    film = lambda which: np.stack([clip.read(f, f + 1)[0] for f in which])
    when = {time: np.array(f) for time, f in TIMES.items()}
    return versions.against(
        film, reader(old), reader(new), when, *(truth.load(name) for name in ("masks", "camera", "assets"))
    )


@pytest.mark.parametrize("fault", NAMES)
def test_the_area_that_got_worse_is_named_and_no_other(truth_domino: Truth, spoiled, fault: str) -> None:
    numbers, notes = compared(truth_domino, spoiled(), spoiled(fault))
    assert notes[0].startswith(f"WORSE than the earlier drawing: {NAMES[fault]}: ") and numbers["areas_worse"] == 1
    numbers, notes = compared(truth_domino, spoiled(fault), spoiled())
    assert notes[0] == "WORSE than the earlier drawing: nothing" and numbers["areas_worse"] == 0


def test_a_drawing_beside_itself_is_neither_better_nor_worse(truth_domino: Truth, spoiled) -> None:
    numbers, notes = compared(truth_domino, spoiled("tape"), spoiled("tape"))
    assert numbers["areas_worse"] == 0 and notes[0].endswith(": nothing") and notes[2] == "better: nothing"


def test_the_report_begins_with_what_got_worse_and_no_gate_comes_from_it(
    inputs: dict, truth_domino: Truth, spoiled, tmp_path
) -> None:
    new, old = [3, 5, 24, 30, 54, 58], [0, 5, 24, 30, 40, 54, 58]
    pictures = {"frames": drawn(truth_domino, tmp_path / "new", new, spoiled(*NAMES))}
    pictures["before"] = drawn(truth_domino, tmp_path / "old", old)
    report = Report.load(call(look, inputs | pictures, tmp_path / "out").outputs["report"])
    assert all(name in report.notes[1] for name in NAMES.values()) and report.metrics["areas_worse"] == 3
    assert "5 frames that both have" in " ".join(report.notes) and not report.gates


def test_an_earlier_drawing_of_other_frames_is_refused(inputs: dict, truth_domino: Truth, tmp_path) -> None:
    pictures = {"frames": drawn(truth_domino, tmp_path / "new", [0, 2, 4])}
    pictures["before"] = drawn(truth_domino, tmp_path / "old", [1, 3, 5])
    with pytest.raises(Refused) as refused:
        call(look, inputs | pictures, tmp_path / "out")
    assert refused.value.code == "no_common_frame"


# --- holes in the tracked motion -------------------------------------------------------------------


def test_a_short_hole_is_closed_smoothly_and_a_long_one_is_not(truth_domino: Truth) -> None:
    camera, assets = truth_domino.load("camera"), truth_domino.load("assets")
    whole = see.film(truth_domino.load("poses"), assets, camera, np.arange(len(camera.t)), camera.t)
    torn = dataclasses.replace(whole, pos=whole.pos.copy(), quat=whole.quat.copy())
    for body, hole in ((0, slice(30, 33)), (1, slice(20, 32))):
        torn.pos[hole, body], torn.quat[hole, body] = np.nan, np.nan
    mended = see.closed(torn)
    assert np.abs(mended.pos[30:33, 0] - whole.pos[30:33, 0]).max() < 0.002
    assert np.isnan(mended.pos[20:32, 1]).all()
    kept = np.isfinite(torn.pos)
    assert (mended.pos[kept] == torn.pos[kept]).all()
