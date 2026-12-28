"""`track.band` against a drawn band whose pull is known at every moment."""

from dataclasses import replace
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
from drawn_band import TOUCH, Drawn, Rubber, make

from real2sim.contract import Assets, CameraProfile, Clip, Masks, Poses, Pull, Refused, call, geom, media, mesh
from real2sim.track.modules import band, place, whole

TOLD = {"touch": TOUCH, "width_m": [0.0210, 0.0006], "length_m": [0.49, 0.03]}  # of a band that nobody measured here


@pytest.fixture(scope="module")
def drawn(tmp_path_factory) -> Drawn:
    return make(tmp_path_factory.mktemp("band"))


def inputs(drawn: Drawn) -> dict:
    return {name: drawn.dir(name) for name in ("clip", "masks", "camera", "assets", "poses")}


def read(drawn: Drawn, out, **change) -> tuple[Pull, dict]:
    job = call(band, inputs(drawn) | change.pop("inputs", {}), out, TOLD | change)
    return Pull.load(job.outputs["pull"]), job.notes


def test_the_pull_comes_back(drawn: Drawn, tmp_path) -> None:
    pull, notes = read(drawn, tmp_path)
    assert (pull.rope, pull.body) == ("strap", "weight") and pull.free[1] == int(TOUCH) < pull.frames[0, 0]
    assert pull.frames[-1, 1] == len(drawn.t) - 1
    off = pull.share - drawn.mean(pull.frames, "share")
    assert (np.abs(off) < 2 * pull.whole_sigma).all() and np.abs(off).max() < 0.06
    np.testing.assert_allclose(pull.rest, drawn.mean(pull.frames, "rest"), atol=0.06)
    assert abs(notes["width_mm"][0] - 1e3 * drawn.mean(np.array([pull.free]), "width")[0]) < 0.2
    assert abs(pull.stretch[0] - drawn.rubber.stretch) < 2 * pull.stretch[1] < 0.2
    assert abs(pull.length[0] - drawn.rubber.stretch * drawn.rubber.long) < 2 * pull.length[1] < 0.15


KNOWN = {"wide": (0.0210, 0.0006), "long": (0.49, 0.03), "exponent": (0.48, 0.011), "stiffer": (1.1, 0.07)}


@pytest.mark.parametrize("seeds", [[1], [2], pytest.param(range(3, 60), marks=pytest.mark.slow)])
def test_any_band_comes_back_within_the_sigmas(seeds, tmp_path) -> None:
    """Bands as different as the sigmas that the module is told, and as many errors in the poses and in the codec's grain. Once
    more with the band known, so that nothing is left but what was read off the film."""
    unknown, known, stretches, wider = [], [], [], []
    for n in seeds:
        rng = np.random.default_rng(n)
        rubber = Rubber(**{k: rng.normal(*v) for k, v in KNOWN.items()}, stretch=rng.uniform(1.25, 1.45))
        made = make(tmp_path / str(n), rubber=rubber, crf=int(rng.integers(24, 31)), seed=n)
        pull, notes = read(made, tmp_path / f"out{n}")
        true, sure = made.mean(pull.frames, "share"), {"width_m": [rubber.wide, 0.0], "stiffer": [rubber.stiffer, 0.0]}
        unknown.append((pull.share - true) / pull.whole_sigma)
        stretches.append((pull.stretch[0] - rubber.stretch) / pull.stretch[1])
        pull, _ = read(made, tmp_path / f"sure{n}", **sure)
        known.append((pull.share - true) / pull.whole_sigma)
        off = np.array(notes["width_mm"]) - 1e3 * made.mean(np.array([pull.free, *pull.frames]), "width")
        wider.append(off[1:] - off[0])
    inside = {"readings": unknown, "readings of a known band": known, "stretches": stretches}
    print({name: f"{np.mean(np.abs(z) < 2):.1%} inside two sigmas, rms {_rms(z):.2f}" for name, z in inside.items()})
    print(f"growth of the width off by {_rms(wider):.3f} mm rms")
    for z in inside.values():
        assert np.mean(np.abs(z) < 2) >= (0.95 if len(seeds) > 1 else 0.7)


def _rms(values: list) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def test_a_reading_is_worth_less_where_its_two_ways_disagree(drawn: Drawn, tmp_path) -> None:
    """The turn that moves the outer edges is off by a degree in the late frames: nobody says so, but the line does."""
    plain, _ = read(drawn, tmp_path / "plain")
    poses, late = Poses.load(drawn.dir("poses")), plain.frames[8, 0]
    off = geom.rotvec_to_quat(np.radians([0.0, 0.0, 1.0]))
    poses.quat["weight"][late:] = geom.quat_mul(off, poses.quat["weight"][late:])
    pull, _ = read(drawn, tmp_path / "off", inputs={"poses": poses.save(tmp_path / "poses")})
    np.testing.assert_allclose(pull.sigma[:8], plain.sigma[:8])
    assert (pull.sigma[8:] > 2 * plain.sigma[8:]).all()
    assert (np.abs(pull.share - drawn.mean(pull.frames, "share")) < 2 * pull.whole_sigma).all()


def test_one_layer_needs_no_line(tmp_path) -> None:
    """A band that only goes up shows both edges of the same layer against the wall, and one of its narrow sides when it turns."""
    made = make(tmp_path / "made", layers=1)
    pull, notes = read(made, tmp_path, layers=1)
    assert (np.abs(pull.share - made.mean(pull.frames, "share")) < 2 * pull.whole_sigma).all()
    off = np.array(notes["width_mm"]) - 1e3 * made.mean(np.array([pull.free, *pull.frames]), "width")
    print("width off by, mm:", off.round(3))
    assert np.abs(off).max() < 0.3  # a third of a pixel
    with pytest.raises(Refused, match="another_band"):
        read(made, tmp_path, layers=1, width_m=[0.0175, 0.0006])


def test_a_reading_rests_on_its_own_frames_and_the_free_ones(drawn: Drawn, tmp_path) -> None:
    """Whoever leaves out the late readings has seen nothing of the late frames, and a scene nothing after the contact."""
    clip, poses = Clip.load(drawn.dir("clip")), Poses.load(drawn.dir("poses"))
    first, _ = read(drawn, tmp_path / "whole", inputs={"clip": _filmed_again(clip, tmp_path / "same")})
    end = first.frames[-1, 0]
    poses.pos["weight"][end:] += [0.05, 0, 0.03]
    poses.quat["weight"][end:] = [1, 0, 0, 0]
    changed = {"clip": _filmed_again(clip, tmp_path / "cut", grey_from=end), "poses": poses.save(tmp_path / "poses")}
    early, _ = read(drawn, tmp_path / "cut_out", inputs=changed)
    for name in ("free", "stretch", "length", "factor", "shift", "lag"):
        assert getattr(early, name) == getattr(first, name), name
    np.testing.assert_array_equal(early.frames, first.frames[:-1])
    for name in ("share", "lift", "sigma"):
        np.testing.assert_allclose(getattr(early, name), getattr(first, name)[:-1], atol=1e-9, err_msg=name)


def _filmed_again(clip: Clip, folder: Path, grey_from: int | None = None) -> Path:
    """The same pictures once more, without a loss, the last ones grey."""
    film = np.array(clip.read(size=(768, 528)))
    film[len(film) if grey_from is None else grey_from :] = 90
    folder.mkdir()
    media.write_video(folder / "film.mp4", film, 30, crf=0)
    return replace(clip, video=folder / "film.mp4").save(folder / "clip")


@pytest.mark.parametrize(
    ("code", "change"),
    [
        ("touch_unknown", {"touch": None}),
        ("band_unknown", {"width_m": None}),
        ("band_unknown", {"layers": 3}),
        ("nothing_hangs_free", {"touch": 5.0}),  # the bar comes into the picture in frame 7
        ("no_shutter", {"inputs": {"poses": {"readout_s": None}, "clip": {"readout_s": None}}}),
        ("band_not_seen", {"inputs": {"masks": "empty"}}),
        ("no_bar", {"inputs": {"assets": "ball"}}),
    ],
)
def test_what_it_cannot_read_it_refuses(drawn: Drawn, tmp_path, code: str, change: dict) -> None:
    kinds = {"clip": Clip, "poses": Poses, "masks": Masks, "assets": Assets}
    for name, how in change.get("inputs", {}).items():
        value = kinds[name].load(drawn.dir(name))
        if how == "empty":
            how = {"bits": {i: 0 * bits for i, bits in value.bits.items()}}
        if how == "ball":
            how = {"meshes": copytree(value.meshes, tmp_path / "meshes")}
            mesh.write_obj(tmp_path / "meshes" / "weight.obj", mesh.sphere(0.07))
        change["inputs"][name] = replace(value, **how).save(tmp_path / name)
    with pytest.raises(Refused) as refused:
        read(drawn, tmp_path / "out", **change)
    assert refused.value.code == code


def test_a_band_that_stays_as_it_is_says_nothing(tmp_path) -> None:
    """A strap that does not stretch is as wide with a load as without."""
    stiff = make(tmp_path / "stiff", rubber=Rubber(exponent=1e-3, wide=0.01825))
    with pytest.raises(Refused, match="band_does_not_change"):
        read(stiff, tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(("size", "tracked"), [((1280, 720), True), ((640, 360), False)])
def test_the_drawn_pillow_as_its_recipes_have_it(synth, size, tracked, tmp_path) -> None:
    """Another renderer, one layer, and a weight that bounces while it hangs free. The pull is that of an engine's run."""
    from real2sim.synth import bending

    camera = CameraProfile(shutter_s=0.011, readout_s=0.030, noise=[1.5e-4, 2e-6])
    truth, about = synth("pillow", size=size, views=(), camera=camera), bending.run()["about"]
    clip, rollout = truth.load("clip"), truth.load("rollout")
    told = {
        "touch": 30 * next(c["t"] for c in rollout.contacts if "kettlebell" in (c["a"], c["b"])),
        "width_m": [bending.BAND * about["stretch"] ** 0.5, 0.0005],
        "length_m": [about["strap_m"] / about["stretch"], 0.01],
        "stiffer": [1.0, 0.01],
        "layers": 1,
        "thick": 0.05,  # 2 of 40 mm, see `bending`
    }
    given = {name: truth.dir(name) for name in ("clip", "masks", "camera", "assets", "poses")}
    if tracked:
        given["poses"] = call(place, given, tmp_path / "place", {"last": 30}).outputs["poses"]
        given["poses"] = call(whole, given, tmp_path / "whole").outputs["poses"]
    pull = Pull.load(call(band, given, tmp_path, told).outputs["pull"])
    share = np.interp(clip.t, rollout.t, rollout.rope_pull["strap"]) / (about["weight_kg"] * geom.GRAVITY)
    true = np.array([share[a : b + 1].mean() for a, b in pull.frames])
    print("read", pull.share.round(3), "+-", pull.whole_sigma.round(3), "true", true.round(3), "stretch", pull.stretch)
    assert (np.abs(pull.share - true) < 2 * pull.whole_sigma).all() and np.abs(pull.share - true).max() < 0.08
    assert abs(pull.stretch[0] - about["stretch"]) < 2 * pull.stretch[1]
