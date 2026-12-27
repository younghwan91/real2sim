"""The measures for a thing that bends, on a world in formulas (`mock_pillow.py`): what is right passes every line, and every mistake breaks
the line that should see it."""

from __future__ import annotations

import fcntl
import hashlib
import os
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import mock_pillow as mock
import numpy as np
import pytest
from mock_pillow import Engine, Law, World

from real2sim.contract import Artifact, ArtifactError, Clip, Masks, Refused, Report, Rollout, Tracks, call, geom, mesh
from real2sim.evaluate import bends as at
from real2sim.evaluate import drawn, gates, seam
from real2sim.evaluate.modules import bends, summary

FIRST, SECOND = "gates-weight-on-pillow.toml", "gates-weight-on-pillow-2.toml"
VIEWS = {"left": 35.0, "right": -35.0}


@dataclass
class Made:
    """The mock world with everything on disk."""

    world: World
    dirs: dict[str, Path]
    scorer: at.Scorer

    def score(self, rollout: Rollout, sound: bool = True) -> at.Numbers:
        """All numbers of one run, as if it were the drawn and the matched one."""
        film, look = self.scorer.film, self.scorer.look
        run = at.Run(rollout, film, look, mock.MASS * mock.G)
        found = at.judged(film, run, self.world.scene) | {"strap_share_end": run.share} | self.scorer.shapes(run)
        found |= at.force_curve(run, mock.MASS)
        return found | at.sound(rollout, self.world.assets, self.world.scene, film.rules) if sound else found


@pytest.fixture(scope="session")
def made(tmp_path_factory: pytest.TempPathFactory) -> Made:
    """Drawing the films takes a while, so the workers of one test run share them."""
    folder = tmp_path_factory.getbasetemp()
    folder = (folder.parent if "PYTEST_XDIST_WORKER" in os.environ else folder) / "mock-pillow"
    folder.mkdir(exist_ok=True)
    with (folder / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        world = World(folder)
        if not (folder / "whole").exists():
            clip, masks = world.film(folder / "main")
            parts: dict[str, Artifact] = {
                "rollout": world.run(), "clip": clip, "masks": masks, "poses": world.poses, "camera": world.camera,
                "assets": world.assets, "tracks": world.tracks(), "scene": world.scene, "params": world.params,
            }  # fmt: skip
            for side, turned in VIEWS.items():
                parts |= {f"{side}_clip": world.film(folder / side, turned)[0], f"{side}_camera": mock.camera(turned)}
            for name, part in parts.items():
                part.save(folder / "saved" / name)
            (folder / "whole").touch()
        else:
            world.assets, world.scene  # noqa: B018  # written again, the same
    dirs = {path.name: path for path in (folder / "saved").iterdir()}
    clip, masks, tracks = Clip.load(dirs["clip"]), Masks.load(dirs["masks"]), Tracks.load(dirs["tracks"])
    return Made(world, dirs, scorer(world, clip, masks, tracks))


def scorer(world: World, clip: Clip, masks: Masks, tracks: Tracks) -> at.Scorer:
    film = at.Film(at.Rules.read(SECOND), clip, masks, world.poses, world.camera, "pillow", "kettlebell", tracks)
    look = at.Look(world.assets, world.camera, film.columns, "pillow", "kettlebell", "strap")
    return at.Scorer(film, look, tracks, world.truth.surface(world.assets, "pillow", 0.0))


@pytest.fixture(scope="session")
def loose(made: Made, tmp_path_factory: pytest.TempPathFactory) -> Made:
    """The same world, only that a cloth of its own lies on the filling, and what is seen hangs on it."""
    world = World(tmp_path_factory.mktemp("loose"), loose=True)
    clip, masks = Clip.load(made.dirs["clip"]), Masks.load(made.dirs["masks"])
    return Made(world, made.dirs, scorer(world, clip, masks, world.tracks()))


@pytest.fixture
def engine(made: Made, monkeypatch: pytest.MonkeyPatch) -> str:
    """The formulas as an engine that a module can load by name."""
    module = types.ModuleType("real2sim.engines.analytic")
    module.load = lambda scene, params: Engine(made.world, scene, {n: q.value for n, q in params.values.items()}, Law())
    monkeypatch.setitem(sys.modules, "real2sim.engines.analytic", module)
    return "analytic"


def broken(numbers: at.Numbers, sets: tuple[str, ...] = ("physics", "inside")) -> set[str]:
    return {name for which in sets for name in at.breaks(gates.lines(SECOND, which), numbers)}


# --- the pieces -----------------------------------------------------------------------------------


def test_the_cord_is_read_from_a_picture_to_a_tenth_of_a_pixel() -> None:
    x, y = np.arange(400) + 0.5, np.arange(160)[:, None] + 0.5
    true = 80 + 25 * np.sin(x / 70) + 6 * np.sin(x / 13)
    cloth = 170 + 25 * np.sin(x / 40 + y / 50)  # folds, much wider than the cord
    share = np.clip(2.5 + 0.5 - np.abs(y - true) / np.sqrt(1 + np.gradient(true) ** 2), 0, 1)
    picture = cloth * (1 - share) + 25 * share + np.random.default_rng(0).normal(0, 1.5, cloth.shape)
    picture[:, 200:215] = cloth[:, 200:215]  # a fold hides it
    found = seam.in_picture(np.repeat(picture[..., None], 3, 2), np.ones(cloth.shape, bool))
    assert np.isnan(found[203:212]).all() and np.isfinite(found[:198]).all()
    off = np.abs(found - true)[np.isfinite(found)]
    assert np.median(off) < 0.1 and np.percentile(off, 95) < 0.35


def test_distance_between_lines_counts_both_ways_and_across() -> None:
    x = np.arange(300) + 0.5
    line = 50 + 0.75 * x  # a slope of 3 to 4
    assert np.median(seam.both_ways(line, line + 10)) == pytest.approx(8, abs=0.05)
    half = np.where(x < 150, line, np.nan)  # the other half is missing: only one of the two ways notices
    far = seam.both_ways(line, half)
    assert np.percentile(far, 50) == pytest.approx(0, abs=0.01) and np.percentile(far, 95) > 100


def test_a_kink_is_no_offset() -> None:
    x = np.arange(652) + 0.5
    film = 560 + 12 * np.sin(x / 90)
    assert seam.kink(film + 10 * (1 - x / 652), film) < 0.4  # 10 px off at one end, fading out
    corners = np.arange(0, 700, 46)
    zigzag = np.interp(x, corners, 3 * (-1.0) ** np.arange(len(corners)))
    assert seam.kink(film + zigzag, film) > 1


def test_a_drawing_shows_the_nearest_thing_at_its_true_size() -> None:
    camera, ball = mock.camera(), mesh.sphere(0.1, 3000)
    centre = np.array([0.0, 1.1, 0.1])
    wall = np.array([[-2, 1.6, -1], [2, 1.6, -1], [2, 1.6, 2], [-2, 1.6, 2]], float)
    things = [
        (ball.vertices + centre, ball.faces, np.full(len(ball.faces), 7)),
        (wall, np.array([[0, 1, 2], [0, 2, 3]]), [2, 2]),
    ]
    picture = drawn.show(things, camera, 2)
    assert (picture > 0).all() and (drawn.show(things[::-1], camera, 2) == picture).all()
    height, width = np.indices(picture.shape) / 2 + 0.25
    ray = np.stack([(width - 640) / 1070, (height - 360) / 1070, np.ones_like(width)], -1)
    middle = geom.transform(geom.invert(camera.T()), centre)
    along = (ray @ middle) / np.linalg.norm(ray, axis=-1)
    hit = np.linalg.norm(middle) ** 2 - along**2 < 0.1**2
    assert (hit != (picture == 7)).sum() < 0.01 * hit.sum()  # half a pixel of the drawing along its outline


def test_the_needed_share_is_read_between_and_beyond_the_runs(made: Made) -> None:
    film, look = made.scorer.film, made.scorer.look

    def runs(let_go: list[float], **law: float) -> list[at.Run]:
        return [at.Run(made.world.run(Law(**law), s), film, look, mock.MASS * mock.G) for s in let_go]

    assert at.needed_share(film, runs([0.5, 0.65, 0.8])) == pytest.approx(mock.SHARE, abs=0.02)
    assert at.needed_share(film, runs([0.5, 0.65, 0.8], young=2.0)) == pytest.approx(1 - 2 * (1 - mock.SHARE), abs=0.05)
    toppled = runs([0.5, 0.65, 0.8])
    for run in toppled[:2]:
        run.stand.lean[:] = 40.0
    assert at.needed_share(film, toppled) is None  # one run left


def test_two_cushions_that_lie_in_each_other_are_seen(tmp_path: Path) -> None:
    """Side by side with a gap, and 6 mm into each other. The depth is the distance to the nearest point of the other's skin."""
    world = World(tmp_path)
    run, (nodes, cells) = world.run(), mock.body()
    wide = np.ptp(nodes[:, 0])
    times = np.arange(3) / 60

    def deepest(gap: float) -> float:
        other = nodes + [wide + gap, 0, 0]
        two = {"pillow": np.stack([nodes] * 3), "pillow_right": np.stack([other] * 3)}
        rollout = replace(run, soft_t=times, soft=two, unloaded={i: x[0] for i, x in two.items()}, pos={}, quat={})
        return float(at.overlap(rollout, world.assets, {"pillow": cells, "pillow_right": cells}, []).max())

    assert deepest(0.004) == 0
    assert deepest(-0.006) == pytest.approx(0.006, abs=0.0015)


# --- what is right --------------------------------------------------------------------------------


def test_the_film_is_read_as_it_was_made(made: Made) -> None:
    film, truth = made.scorer.film, made.world.truth
    assert film.contact == pytest.approx(89.0, abs=0.8)
    sunk = (mock.LANDS - truth.pos["kettlebell"][:, 2])[(film.t[film.last] * 240).astype(int)].mean()
    assert sunk == pytest.approx(mock.DEPTH, abs=1e-3)
    for frames, state, _ in film.moments.values():
        made_ = made.scorer.look.state(truth, float(film.t[frames].mean()))
        assert np.median(seam.both_ways(state.cord, made_.cord)) < 0.25
        assert np.percentile(at.apart(at.border(state.mask), at.border(made_.mask)), 95) < 1.5


def test_a_right_result_keeps_every_line_of_both_versions(made: Made, engine: str, tmp_path: Path) -> None:
    windows = {"left_window": [150, 330, 800, 520], "right_window": [0, 330, 420, 520]}
    reports: dict[str, Path] = {}
    for file, controls in ((FIRST, "enough"), (SECOND, "all")):
        asked = {"file": file, "engine": engine, "controls": controls, **windows}
        out = call(bends, made.dirs, tmp_path / file, asked).outputs["report"]
        earlier = {"earlier": reports[FIRST]} if reports else {}
        asked = {"file": file, "sha256": _sha(file), "gates": ["physics", "fitted", "inside"]}
        reports[file] = call(summary, {"bends": out, **earlier}, tmp_path / f"{file}-sum", asked).outputs["report"]
    second = Report.load(reports[SECOND])
    assert not [g for g in second.gates if not g["passed"]], [g for g in second.gates if not g["passed"]]
    assert second.metrics["bends/strap_share_needed"] == pytest.approx(mock.SHARE, abs=0.02)
    assert second.metrics["bends/stiffer/strap_share_needed"] < 0.4
    assert second.metrics["bends/softer/strap_share_needed"] > 0.8
    # The first version has other runs of the hand, 0 to 0.3, and has to carry them on in a straight line to 0.68. That is a poor reading,
    # but its line only asks for 0 or more; twice the stiffness is caught by the way down.
    first = Report.load(reports[FIRST])
    assert not [g for g in first.gates if not g["passed"]], [g for g in first.gates if not g["passed"]]
    assert first.metrics["bends/strap_share_needed"] > 0.75
    # One run each is enough for the controls: a wrong stiffness shows on the way down
    assert all(first.metrics[f"bends/{name}_breaks_of_the_kept"] >= 1 for name in ("stiffer", "softer", "no_cover"))
    assert "bends/stiffer/strap_share_needed" not in first.metrics
    said = "\n".join(second.notes)
    assert (
        "bends/force_curve_off | no such line | 0 (<= 0) kept" in said and _sha(FIRST) in said and _sha(SECOND) in said
    )
    assert "10 % of the cases" in said and "outside of them by 0.02 itself" in said and "count as checked" in said
    assert (reports[SECOND].parents[1] / SECOND / "report" / "bends.png").exists()


def _sha(file: str) -> str:
    return hashlib.sha256((gates.FOLDER / file).read_bytes()).hexdigest()


# --- what is wrong --------------------------------------------------------------------------------


def tilted(rollout: Rollout, axis: list[float], degrees: float) -> Rollout:
    """The weight goes over, once it is down."""
    share = np.clip((rollout.t - mock.TOUCH - 1) / 1.5, 0, 1)
    turn = geom.rotvec_to_quat(np.radians(degrees) * share[:, None] * np.array(axis))
    return replace(rollout, quat={"kettlebell": geom.quat_mul(turn, rollout.quat["kettlebell"])})


def lower(rollout: Rollout, metres: float) -> Rollout:
    return replace(rollout, pos={"kettlebell": rollout.pos["kettlebell"] - [0, 0, metres]})


def pushed_through(rollout: Rollout) -> Rollout:
    nodes = rollout.soft["pillow"].copy()
    high = nodes[0, :, 2].argmax()
    nodes[-60:, high, 2] = -0.1
    return replace(rollout, soft={"pillow": nodes})


WRONG: dict[str, tuple[Callable[[World], Rollout], set[str]]] = {
    "the pillow sags before anything touches it": (lambda w: w.run(Law(sag=0.0024)), {"before_contact_px"}),
    "three frames late": (lambda w: w.run(late=3), {"contact_off_frames"}),
    "the strap is let go at the contact": (lambda w: w.run(speed=8.0), {"way_rms_share"}),
    "half as fast": (lambda w: w.run(speed=0.5), {"way_rms_share"}),
    "it bounces": (lambda w: w.run(Law(swing=0.02)), {"climb_px"}),
    "no cover": (lambda w: w.run(Law(cover=0.0)), {"front_off_share", "front_far_off_share", "piping_median_px"}),
    "the dent lies 4 cm aside": (lambda w: w.run(Law(aside=0.04)), {"aside_px", "outline_p95_px"}),
    "the front rises too early": (lambda w: w.run(Law(late=1.0)), {"ahead_rise_off", "ahead_off_share", "piping_median_px"}),
    "a softer beginning of the law": (lambda w: w.run(Law(power=1.6)), {"force_curve_off"}),
    "a hand that carries 0.3": (lambda w: w.run(let_go=0.3), {"strap_share_end"}),
    "it topples to the side": (lambda w: tilted(w.run(), [0, 1, 0], 37), {"lean_off_deg"}),
    "it falls forward": (lambda w: tilted(w.run(), [1, 0, 0], 37), {"nod_off_deg"}),
    "nothing brakes its turn": (lambda w: tilted(w.run(), [0, 0, 1], 20), {"turn_off_deg"}),
    "the weight lies in the cloth": (lambda w: lower(w.run(), 0.02), {"overlap_above_2mm_ms"}),
    "a cell is turned inside out": (lambda w: pushed_through(w.run()), {"cells_inside_out"}),
}  # fmt: skip


UNSOUND = {"overlap_above_2mm_ms", "cells_inside_out"}


@pytest.mark.parametrize("mistake", WRONG)
def test_every_mistake_breaks_its_line(made: Made, mistake: str) -> None:
    run, expected = WRONG[mistake]
    assert expected <= broken(made.score(run(made.world), sound=bool(expected & UNSOUND))), mistake


def test_the_true_run_breaks_nothing(made: Made) -> None:
    assert not broken(made.score(made.world.run()))


def test_of_a_loose_cover_the_cloth_is_measured_and_not_the_filling(loose: Made) -> None:
    run, scene = loose.world.run(), loose.world.scene
    flat = loose.world.run(Law(cover=0.0))
    assert not broken(loose.score(run))
    hidden = broken(loose.score(replace(run, soft=flat.soft), sound=False))
    assert not hidden & {"front_off_share", "front_far_off_share", "piping_median_px", "outline_p95_px"}, hidden
    seen = broken(loose.score(replace(run, cover=flat.cover), sound=False))
    assert {"front_off_share", "front_far_off_share", "piping_median_px"} <= seen, seen
    sags = replace(run, cover=loose.world.run(Law(sag=0.0024)).cover)
    assert "before_contact_px" in broken(loose.score(sags, sound=False))
    stays = replace(run, cover={"pillow": np.repeat(scene.cover0["pillow"][None], len(run.soft_t), 0)})
    assert "overlap_above_2mm_ms" in broken(at.sound(stays, loose.world.assets, scene, loose.scorer.film.rules))


def test_a_filling_that_leaves_its_cover_is_told(loose: Made) -> None:
    run, scene = loose.world.run(), loose.world.scene
    body, cloth = scene.soft0["pillow"], scene.cover0["pillow"]
    wide = (cloth - cloth.mean(0)) * 1.05 + cloth.mean(0)

    def out(cover: np.ndarray) -> float:
        shapes = {name: {"pillow": np.stack([x] * 3)} for name, x in (("soft", body), ("cover", cover))}
        return at.escaped(replace(run, soft_t=run.soft_t[:3], **shapes), scene)

    assert out(wide) == 0
    assert out(wide + [0.03, 0, 0]) == pytest.approx(0.03 - 0.05 * mock.HALF[0], abs=0.003)
    assert at.escaped(replace(run, cover={}), scene) is None


def test_points_tied_to_another_mesh_are_refused(made: Made, loose: Made) -> None:
    with pytest.raises(ArtifactError, match="tied to another mesh"):
        loose.scorer.look.through(loose.world.camera, 652).tie(made.world.tracks())


def test_what_an_engine_draws_by_itself_is_what_is_measured(made: Made) -> None:
    run = made.world.run()
    for law, asked in ((Law(), False), (Law(cover=0.0), True)):
        skin = made.world.run(law).surface(made.world.assets, "pillow", run.soft_t).astype(np.float32)
        found = broken(made.score(replace(run, drawn={"pillow": skin}), sound=False))
        assert ({"front_off_share", "front_far_off_share", "piping_median_px"} <= found) is asked, found


def test_a_run_that_never_gets_so_deep_is_not_measured(made: Made) -> None:
    shallow = made.score(made.world.run(Law(young=8.0), let_go=0.68), sound=False)
    assert (
        shallow["piping_median_px"] is None and shallow["front_off_share"] is None and shallow["ahead_rise_off"] is None
    )
    assert shallow["piping_median_px_25%"] is not None  # so far it can be compared
    never = made.world.run(late=1000)
    assert not never.contacts and made.score(never, sound=False)["way_rms_share"] is None


def test_the_frames_that_a_fit_may_see_answer_for_themselves(made: Made) -> None:
    """What goes wrong only later must not look as if a fit could have known it."""
    film, lines = made.scorer.film, [line for name in ("physics", "inside") for line in gates.lines(SECOND, name)]

    def told(rollout: Rollout) -> tuple[at.Numbers, str]:
        run = at.Run(rollout, film, made.scorer.look, mock.MASS * mock.G)
        found = made.score(rollout, sound=False) | {f"fit/{k}": v for k, v in made.scorer.early(run).items()}
        return found, at.who_may_know(lines, found, film.rules.fit_until)

    found, said = told(made.world.run())
    asked = {line["metric"].partition("/")[2] for line in lines}
    early = {name.partition("/")[2]: value for name, value in found.items() if name.startswith("fit/")}
    assert not broken({name: value for name, value in early.items() if name in asked}), early
    assert said.count("none") == 3
    turned = made.world.run()
    share = np.clip((turned.t - 5.0) / 1.5, 0, 1)  # from frame 150 on
    late = replace(
        turned, quat={"kettlebell": geom.rotvec_to_quat(np.radians(37) * share[:, None] * np.array([0, 1, 0]))}
    )
    found, said = told(late)
    assert "lean_off_deg" in broken(found) and "are kept in them: lean_off_deg" in said, said
    found, said = told(made.world.run(Law(late=1.0), let_go=0.3))
    first, _, last = said.partition("need the end: ")
    assert "piping_median_px" in first and "strap_share_end" in last and "ahead_rise_off" in last, said


def test_the_search_for_the_hand_follows_the_bend_of_the_curve() -> None:
    def depth(share: float) -> float:
        return 101 - 40 * share**2.2

    tried = {s: depth(s) for s in (0.5, 0.65, 0.8)}
    found = at._guess(tried, 78.0)
    assert depth(found) == pytest.approx(78.0, rel=at.SAME_DEPTH)
    outside = at._guess(tried, 95.0)
    assert 0 < outside < 0.5 and at._guess({0.1: 5.0, 0.2: 5.0}, 4.0) is None


def test_few_points_are_no_front(made: Made) -> None:
    few = np.zeros_like(made.scorer.use)
    few[np.flatnonzero(made.scorer.use)[::12]] = True
    run = at.Run(made.world.run(), made.scorer.film, made.scorer.look)
    found, squares = at.front(made.scorer.film, run, few, 60, "front")
    assert found["front_off_share"] is None and at.ahead(made.scorer.film, run, squares)["ahead_off_share"] is None


def test_it_refuses_what_means_nothing(made: Made, tmp_path: Path) -> None:
    dirs = {name: made.dirs[name] for name in ("rollout", "clip", "masks", "poses", "camera", "assets")}
    bare = replace(made.world.camera, metric=False, scale_anchor="none").save(tmp_path / "camera")
    with pytest.raises(Refused, match="no_scale"):
        call(bends, dirs | {"camera": bare}, tmp_path / "out")
    alone = replace(made.world.run(), contacts=[]).save(tmp_path / "rollout")
    with pytest.raises(Refused, match="nothing_to_measure"):
        call(bends, dirs | {"rollout": alone}, tmp_path / "out")
    run = made.world.run()  # with something that was simulated apart, as `sheet.join` makes it
    more = {"soft": {"sheet": np.zeros((len(run.soft_t), 3, 3), np.float32)}, "unloaded": {"sheet": np.zeros((3, 3))}}
    both = replace(run, **{name: getattr(run, name) | table for name, table in more.items()}).save(tmp_path / "both")
    with pytest.raises(Refused, match="other_scene: the scene does not know sheet"):
        call(bends, dirs | {"rollout": both, "scene": made.dirs["scene"]}, tmp_path / "out")
