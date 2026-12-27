"""The look of a pillow under a weight, on pictures put together from formulas: what lies a little aside and has its own grain passes, and
every mistake breaks the line that should see it."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mock_pillow as mock
import numpy as np
import pytest
from mock_pillow import Law, World

from real2sim.contract import Clip, Frames, Masks, Refused, Report, Rollout, call, media
from real2sim.evaluate import bends as at
from real2sim.evaluate import cloth, gates
from real2sim.evaluate.cloth import Moments, Shown
from real2sim.evaluate.modules import cloth as module

FILE = "gates-weight-on-pillow-2.toml"
RULES = at.Rules.read(FILE)
Y, X = np.indices((720, 652)).astype(np.float32)
TABLE = Y > 600


def pattern(seed: int) -> np.ndarray:
    """(H, C) folds of about 20 px, with a strength of one."""
    noise = np.random.default_rng(seed).normal(size=Y.shape).astype(np.float32)
    made = cv2.GaussianBlur(noise, (0, 0), 3) - cv2.GaussianBlur(noise, (0, 0), 7)
    return made / made.std()


@dataclass(frozen=True)
class Painted:
    """What there is to get wrong. The first values are the film's."""

    cloth: float = 1.0  # its brightness, on the front and on the back
    left: float = 1.0  # and that of its left edge
    folds: float = 0.09
    which: int = 0
    back: float = 1.0
    back_folds: float = 0.09
    rises: bool = True  # the back comes into view beside the weight
    print_: bool = True
    coat: float = 1.0
    glint: float = 0.8  # of the bare iron
    cord: float = 5.0  # px thick
    strap: bool = True
    narrow: float = 0.0  # px that the painted strap is narrower than the simulated one, on its left
    band: float = 0.8  # light on the wall right of the weight, where a shadow lies at the end
    shadow: float = 0.3  # of the hanging weight on the pillow
    gap: float = 0.25  # light on the table right below the pillow

    def show(self, weight: float, end: bool = True, near: bool = False) -> Shown:
        """The weight's middle lies in row `weight`; `end`: it is down; `near`: it hangs right above the pillow."""
        body = ((X - 400) / 85) ** 2 + ((Y - weight) / 95) ** 2 < 1
        ring = np.hypot(X - 400, (Y - weight + 110) * 0.9)
        steel = (ring > 45) & (ring < 66) & ~body
        strap = (np.abs(X - 400) < 9) & (Y < weight - 170)
        seen = np.abs((X - 300) / 345) ** 2.5 + np.abs((Y - 450) / 140) ** 2.5 < 1
        rim = weight + 85
        seen &= (Y > rim) | (self.rises & end)
        light = np.where(X > 400, self.band if end else 1.0, 1.0) * (0.3 + 0.05 * X / 652)
        light = np.where(TABLE, 0.15, light)
        lowest = np.where(seen.any(0), 719 - seen[::-1].argmax(0), 0)
        light = np.where(TABLE & (Y > lowest) & (Y < lowest + 46), light * self.gap, light)
        above = Y < rim
        folds = np.where(above, self.back_folds, self.folds) * pattern(self.which)
        cloth_ = 0.4 * self.cloth * np.where(above, self.back, 1.0) * np.where(X < 90, self.left, 1.0) * (1 + folds)
        if near:
            cloth_ = cloth_ * (1 - self.shadow * np.exp(-((X - 400) ** 2 + (Y - 340) ** 2) / 70**2))
        light = np.where(seen, cloth_, light)
        light = np.where(seen & (np.abs(Y - 500 - 10 * np.sin(X / 60)) < self.cord / 2), 0.002, light)
        light = np.where(steel, 0.03 * (1 + self.glint * np.sin(X / 4)), light)
        light = np.where(body, 0.007 * self.coat * (1 + 0.3 * np.sin(X / 9)), light)
        light = np.where(strap & self.strap & (X > 391 + self.narrow), 0.02, light)
        colour = light[..., None] * np.array([1.0, 0.97, 0.93], np.float32)
        if self.print_:
            blue = body & (np.abs(Y - weight - 60) < 9) & (np.abs(X - 400) < 25)
            colour = np.where(blue[..., None], np.array([0.007, 0.009, 0.02], np.float32), colour)
        weight_ = body | steel
        return Shown(colour.astype(np.float32), seen & ~weight_, weight_, strap, {"coat": body, "steel": steel})

    def moments(self) -> Moments:
        return Moments(self.show(150, end=False), self.show(190, end=False, near=True), self.show(260))


def aside(shown: Shown, right: float, seed: int, grain: float = 1.0) -> Shown:
    """The same picture a little to the right, with grain of its own in levels."""
    way = np.array([[1, 0, right], [0, 1, 0]], np.float32)

    def moved(x: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(x.astype(np.float32), way, x.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)

    noise = np.random.default_rng(seed).normal(0, grain, shown.light.shape)
    light = cloth.linear((cloth.levels(moved(shown.light)) + noise) / 255.0)
    things = (moved(m) > 0.5 for m in (shown.cloth, shown.weight, shown.strap))
    return Shown(light.astype(np.float32), *things, {name: moved(m) > 0.5 for name, m in shown.parts.items()})


def taken(made: Painted, seed: int, right: float = 0.0) -> Moments:
    """The three moments, each with its own grain, the last one a little aside."""
    parts = made.moments()
    return Moments(
        *(aside(s, right * (k == 2), seed + k) for k, s in enumerate((parts.start, parts.before, parts.end)))
    )


def score(made: Painted, right: float = 0.0, film_right: float = 0.0) -> at.Numbers:
    film = taken(Painted(), 10, film_right)
    seen = film.start.cloth | film.start.weight | film.start.strap
    return cloth.compare(film, taken(made, 0, right), RULES, TABLE, seen)


def broken(numbers: at.Numbers) -> set[str]:
    return set(at.breaks(gates.lines(FILE, "look"), numbers))


def test_the_same_scene_with_its_own_grain_keeps_every_line() -> None:
    assert not broken(score(Painted())), score(Painted())


def test_a_pillow_three_pixels_aside_is_no_worse() -> None:
    assert not broken(score(Painted(), 3.0))


def test_a_strap_between_two_pixels_breaks_the_frozen_line_and_not_the_number_beside_it() -> None:
    """A fault of the line as it was frozen: its smooth edges in the film, where it hangs between two pixels, have levels that a drawing on whole
    pixels does not have. Known, and not repaired there."""
    found = score(Painted(), film_right=0.5)
    assert broken(found) == {"strap_off_share"} and found["strap_off_between"] < 0.005
    assert score(Painted(), 7.0)["strap_off_between"] > 0.05


WRONG: dict[str, tuple[Painted, set[str]]] = {
    "a start that is a tenth lighter": (Painted(cloth=1.1), {"start_off"}),
    "the cloth is an eighth darker": (Painted(cloth=0.87), {"cloth_light_median"}),
    "one side lies in the dark": (Painted(left=0.6), {"cloth_light_p95"}),
    "smooth cloth": (Painted(folds=0.03), {"cloth_folds_share"}),
    "folds of the right strength in other places": (Painted(which=1), {"same_folds_share"}),
    "nothing rises behind the weight": (Painted(rises=False), {"back_area_off"}),
    "the back is too dark": (Painted(back=0.75), {"back_light_off"}),
    "no folds on the back": (Painted(back_folds=0.0), {"back_folds_off"}),
    "no print": (Painted(print_=False), {"print_seen_off"}),
    "a grey coat": (Painted(coat=3.0), {"parts_level_off"}),
    "iron without glint": (Painted(glint=0.1), {"parts_spread_off"}),
    "no shadow on the wall": (Painted(band=1.0), {"wall_light_off"}),
    "no shadow under the hanging weight": (Painted(shadow=0.0), {"weight_shadow_off"}),
    "light under the pillow": (Painted(gap=1.0), {"table_gap_off"}),
    "no strap": (Painted(strap=False), {"strap_off_share"}),
}


@pytest.mark.parametrize("mistake", WRONG)
def test_every_mistake_breaks_its_line(mistake: str) -> None:
    made, expected = WRONG[mistake]
    assert expected <= broken(score(made)), mistake


def test_every_line_has_its_mistake() -> None:
    asked = {line["metric"].partition("/")[2] for line in gates.lines(FILE, "look")}
    assert asked == set().union(*(expected for _, expected in WRONG.values()))


def test_numbers_beside_the_lines_say_which_part_it_is() -> None:
    same, made = score(Painted()), score(Painted(cord=9.0, coat=2.0, back_folds=0.03))
    assert same["cord_wide_film"] == pytest.approx(5, abs=0.4) and same["cord_wide_drawn"] == pytest.approx(5, abs=0.4)
    assert made["cord_wide_drawn"] == pytest.approx(9, abs=0.5)
    assert (
        made["coat_level_drawn"] > 1.3 * made["coat_level_film"]
        and made["hanging_coat_level_drawn"] > 1.3 * made["hanging_coat_level_film"]
    )
    assert made["steel_level_drawn"] == pytest.approx(made["steel_level_film"], rel=0.05)
    for side in ("left", "right"):
        assert made[f"back_{side}_folds_drawn"] < 0.6 * made[f"back_{side}_folds_film"]


def test_wall_beside_a_narrower_strap_is_no_glint_on_it() -> None:
    """The mask of the drawn strap comes from the simulated mesh. The line keeps that; the number beside it finds the strap's edges."""
    made = score(Painted(narrow=6.0))
    assert "parts_spread_off" in broken(made) and made["parts_spread_off_seen"] < 0.585
    flat = score(Painted(narrow=6.0, glint=0.1))
    assert flat["parts_spread_off_seen"] > 0.585  # the bare iron still counts


def test_what_is_not_drawn_is_not_measured() -> None:
    film = Painted().moments()
    seen = film.start.cloth
    late = cloth.compare(film, replace(film, start=None, before=None), RULES, TABLE, seen)
    assert late["start_off"] is late["weight_shadow_off"] is late["wall_light_off"] is None
    assert late["cloth_light_median"] == 0
    early = cloth.compare(film, replace(film, end=None), RULES, TABLE, seen)
    assert early["start_off"] == 0 and early["cloth_light_median"] is None and early["strap_off_share"] is None


# --- the module, on the drawn world ----------------------------------------------------------------

SHOWN = [40, 84, 85, 86, 234, 235, 236, 237, 238, 239]


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[World, Clip, Masks, dict[str, Path]]]:
    made = World(tmp_path_factory.mktemp("pillow"))
    clip, masks = made.film(made.folder / "film")
    parts = {
        "clip": clip,
        "masks": masks,
        "camera": made.camera,
        "assets": made.assets,
        "poses": made.poses,
        "scene": made.scene,
    }
    yield made, clip, masks, {name: part.save(made.folder / "saved" / name) for name, part in parts.items()}


def drawn(world: World, rollout: Rollout, folder: Path, numbers: list[int]) -> dict[str, Path]:
    """What a renderer would hand on: the painter that drew the film, asked for another run."""
    (folder / "images").mkdir(parents=True)
    for k, n in enumerate(numbers):
        media.write_image(folder / "images" / f"{k:06d}.png", world.picture(rollout, n / mock.FPS)[0])
    frames = Frames(folder / "images", mock.SIZE, world.camera.t[numbers], "full", renderer="painted")
    return {"frames": frames.save(folder / "frames"), "rollout": rollout.save(folder / "rollout")}


def test_the_module_finds_the_moments_by_the_depth(
    world: tuple[World, Clip, Masks, dict[str, Path]], tmp_path: Path
) -> None:
    made, _, _, dirs = world
    right = Report.load(
        call(module, dirs | drawn(made, made.run(), tmp_path / "right", SHOWN), tmp_path / "a", {"file": FILE}).outputs[
            "report"
        ]
    )
    assert right.metrics["start_off"] < 1.5 and right.metrics["cloth_light_median"] < 0.03
    assert right.metrics["back_area_off"] < 0.1 and right.metrics["cloth_cells"] > 50
    assert any("the end of the drawing is held against frames" in note for note in right.notes)
    flat = drawn(made, made.run(Law(cover=0.0)), tmp_path / "flat", [150, 151, 152, 153, 154, 155])
    wrong = Report.load(call(module, dirs | flat, tmp_path / "b", {"file": FILE}).outputs["report"])
    assert wrong.metrics["start_off"] is None and wrong.metrics["weight_shadow_off"] is None
    assert (wrong.metrics["cloth_light_p95"] or 1) > 2 * right.metrics["cloth_light_p95"]


def test_the_module_refuses_what_is_no_result(
    world: tuple[World, Clip, Masks, dict[str, Path]], tmp_path: Path
) -> None:
    made, _, _, dirs = world
    asked = replace(made.run(), driver_force={"kettlebell": np.zeros((len(made.run().t), 3))})
    with pytest.raises(Refused, match="no_result"):
        call(module, dirs | drawn(made, asked, tmp_path / "in", SHOWN[-6:]), tmp_path / "out", {"file": FILE})
