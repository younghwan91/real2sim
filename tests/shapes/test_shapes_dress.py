"""`shapes.dress` on a film whose stick, tape, axis and speed are known."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import shapes_truth as truth

from real2sim.contract import Assets, Refused, call, media, mesh
from real2sim.shapes.modules import dress

CHECK = {"frames": [0, 12, 27], "window": [180, 60, 600, 260]}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shapes")
    film = truth.film(folder / "in")
    job = call(dress, film.inputs, folder / "out", {**film.params, "check": CHECK})
    print(json.dumps(job.notes))
    return film, job.notes, Assets.load(film.inputs["assets"]), Assets.load(folder / "out" / "assets")


def test_the_turn_is_measured_not_believed(made) -> None:
    """The poses given turn about an axis 2.9 mm beside the real one, one per cent too slowly."""
    _, notes, _, _ = made
    assert np.hypot(*np.subtract(notes["axis_mm"], [truth.TURN.x * 1e3, truth.TURN.y * 1e3])) < 0.3
    assert abs(notes["deg_per_s"] / np.degrees(truth.TURN.rate) - 1) < 0.004


def test_the_wood_has_its_length_and_lies_on_the_disc(made) -> None:
    film, notes, _, after = made
    assert abs(notes["end_mm"][0] - film.rod.x[-1] * 1e3) < 0.7
    assert abs(notes["above_disc_mm"]) < 0.3  # what the edges alone say, before the wood is laid down
    assert notes["edge_rms_px"] < 0.25
    look = mesh.read_obj(after.visual_path("stick"))
    height = look.vertices[:, 2] + 1.7e-3  # above the disc: the poses hold the asset that high
    assert abs(height.min()) < 1.5e-4
    assert abs(height.max() - (film.rod.top(np.array([0.03]))[0] + 3.5e-4)) < 5e-4


def test_the_tape_is_moved_onto_the_one_in_the_film(made) -> None:
    film, notes, _, _ = made
    move = np.array([*notes["outline_moved_mm"], np.radians(notes["outline_turned_deg"])])
    off = [truth.tape.shifted(mine["outline"], move) - np.array(real["outline"], float)
           for mine, real in zip(film.params["tape"], truth.STRIPS)]  # fmt: skip
    before = [np.array(mine["outline"]) - np.array(real["outline"], float)
              for mine, real in zip(film.params["tape"], truth.STRIPS)]  # fmt: skip
    left, was = (np.sqrt((np.concatenate(o) ** 2).sum(1).mean()) for o in (off, before))
    print(f"corners of the tape {left:.2f} mm beside the real ones, {was:.2f} in the recipe")
    assert left < 0.6 * was


def test_it_looks_like_the_film(made) -> None:
    """The true shape itself overlaps by 0.76 to 0.86 with where these small pictures differ from the empty disc."""
    _, notes, _, _ = made
    assert max(notes["pixels_off_by_10_percent"].values()) < 1
    assert min(notes["outline_overlap"].values()) > 0.75


def test_only_the_look_of_the_thing_changes(made) -> None:
    _, _, before, after = made
    for old, new in zip(before.items, after.items, strict=True):
        changed = {k for k in vars(old) if getattr(old, k) != getattr(new, k)}
        assert changed == ({"visual", "texture"} if old.id == "stick" else set())
    for file in Path(before.meshes).iterdir():
        assert (Path(after.meshes) / file.name).read_bytes() == file.read_bytes()
    new = {f.name for f in Path(after.meshes).iterdir()} - {f.name for f in Path(before.meshes).iterdir()}
    assert new == {"stick_look.obj", "stick_look.png"}


def test_the_texture_has_the_colours_of_the_film(made) -> None:
    """Of the wood the frames see the top and one side. The rest is only a guess, and darker."""
    _, _, _, after = made
    picture = media.read_image(Path(after.meshes) / after.get("stick").texture).astype(float)
    text = after.visual_path("stick").read_text()
    assert "usemtl tape" in text and "usemtl wood" in text
    bright = picture.sum(-1) > 300
    assert np.abs(np.percentile(picture[bright], 75, axis=0) - truth.WOOD).max() < 13
    dark = picture[(picture.sum(-1) > 30) & ~bright]
    assert np.abs(np.median(dark, 0) - truth.PLASTIC * np.array(truth.DISC)).max() < 8


def test_no_wood_shows_on_the_tape(made) -> None:
    """At the ends of a strip a pixel of the film holds tape and wood: such places take the colour next to them."""
    _, _, _, after = made
    path = after.visual_path("stick")
    look, picture = mesh.read_obj(path), media.read_image(path.parent / after.get("stick").texture).astype(float)
    group, groups = "", []
    for line in path.read_text().splitlines():
        group = line.split()[1] if line.startswith("usemtl") else group
        groups += [group] * line.startswith("f ")
    u, v = np.moveaxis(look.uv.mean(1), -1, 0)
    colour = picture[((1 - v) * picture.shape[0]).astype(int), (u * picture.shape[1]).astype(int)]
    tape = np.array(groups) == "tape"
    assert tape.sum() > 1000 and (~tape).sum() > 1000
    assert (colour[tape].sum(-1) < 150).all()  # the wood has 500, the tape 104


@pytest.mark.parametrize(
    ("change", "code"),
    [({"thing": "spoon"}, "no_such_thing"), ({"thing": "block"}, "no_pose"), ({"disc": "plate"}, "no_disc")],
)
def test_it_refuses_what_it_was_not_given(made, tmp_path, change, code) -> None:
    film, *_ = made
    with pytest.raises(Refused) as refused:
        call(dress, film.inputs, tmp_path, {**film.params, "step": 6, **change})
    assert refused.value.code == code


def test_it_refuses_wood_too_thin_to_measure(truth_domino, tmp_path) -> None:
    inputs = {name: truth_domino.dir(name) for name in ("clip", "masks", "camera", "assets", "poses")}
    with pytest.raises(Refused) as refused:
        call(dress, inputs, tmp_path, {"step": 6})
    assert refused.value.code == "too_small"


def test_bare_wood_is_fitted_alone(tmp_path) -> None:
    film = truth.film(tmp_path / "in", taped=False)
    job = call(dress, film.inputs, tmp_path / "out", film.params)
    print(json.dumps(job.notes))
    assert "disagreement" not in job.notes  # there is no pattern on the disc
    assert abs(job.notes["end_mm"][0] - film.rod.x[-1] * 1e3) < 0.7
    assert abs(job.notes["above_disc_mm"]) < 0.3
    assert job.notes["edge_rms_px"] < 0.25
    assert max(job.notes["poses_off_px"].values()) < 0.3
