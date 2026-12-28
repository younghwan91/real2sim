"""A computed crash as films beside the real ones, drawn by many free runners at once. `.github/workflows/film.yml` calls the parts:

crash_film.py given OUT [FROM]       what the others need. FROM holds `structure`, `impact` and `course`; without it the made-up crash
crash_film.py dress GIVEN LOOK       the car's skin with the breaks of this course, and the `appearance` in LOOK. Without it: plain colours
crash_film.py draw GIVEN OUT K N     every N-th picture of every view, from the K-th on
crash_film.py film GIVEN DRAWN OUT   puts the pictures of all folders in DRAWN together and lays them beside the recordings
"""

from __future__ import annotations

import argparse
import os
import shutil
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np

from real2sim.contract import Archive, Camera, Clip, Course, Frames, Impact, Structure, call, geom, media
from real2sim.core import clips

CLIP = "nhtsa-yaris-5677"
MODEL = "2010-toyota-yaris-coarse-v1l.zip"
FILMS = {"right": "films/v05677C013.avi", "below": "films/v05677C008.avi"}
VIEWS = {"right_drawn": ("right", "car"), "below_drawn": ("below", "car"), "steel": ("right", "strain")}
LOOK = "recipes/looks/yaris-5677.toml"
# From the tail at the touch to the wall's edge and from the boxes on the roof to the floor; below without what is written into the film
CROPS = {"right": [4, 292, 1500, 568], "below": [2, 14, 1500, 810]}
RATE = 1000.0  # pictures a second
PICTURES = 151  # of the films: 20 ms before the laboratory's trigger and 130 after it
EVERY = int(os.environ.get("EVERY", "1"))  # only every so many of them, to rehearse
EXPOSURE = 0.00097  # s, as long as the smear of what stands on the car's door
SAMPLES, SKIN_SAMPLES = 8, 32  # rays per pixel, in plain colours and in the car's own skin
SHEET = [10, 30, 40, 50, 60, 80, 100, 140]
CREDIT = "Real film: NHTSA test 5677, public domain. Car model: CCSA, George Mason University, for FHWA"
ABOUT = [
    "One run of OpenCourant from the first touch on; nothing in its motion comes from the film.",
    "A first run, to see whether the engine is sound: the car as its makers published it, not yet settled on its springs, without dummies, "
    + "nothing fitted.",
]
IN_ITS_SKIN = "Hall and lamps are taken from the film, the car is drawn."


def fetched(*names: str) -> list[Path]:
    wanted = [file for file in clips.files(CLIP) if file.name in names]
    if problems := clips.fetch(wanted):
        raise SystemExit("; ".join(problems))
    return [next(file.path for file in wanted if file.name == name) for name in names]


def given(out: Path, made: list[Path]) -> None:
    """What was measured in the films lies in `work` until a step finds it: the cameras, and `impact`, with the wall and the moment of the touch."""
    clock = np.arange(PICTURES) / RATE
    for name in FILMS:
        replace(Camera.load(Path("work") / name), t=clock).save(out / name)
    measured = Impact.load(Path("work") / "impact")
    measured.save(out / "impact")
    if made:
        first = {
            name: next(place / name for place in made if (place / name).exists())
            for name in ("structure", "impact", "course")
        }
        shutil.copytree(first["structure"], out / "structure")
        told, course = Impact.load(first["impact"]), Course.load(first["course"])
        if measured.since(0.0) - EXPOSURE < course.t[0]:  # an engine may begin at the touch
            course = course.with_run_up(
                Structure.load(out / "structure"), told, np.arange(-0.03, course.t[0], 1 / RATE)
            )
        in_the_film(course, told, measured).save(out / "course")
        return
    from real2sim.car.modules import read
    from real2sim.crash.modules import mock

    Archive(fetched(MODEL)[0]).save(out / "deck")
    call(read, {"deck": out / "deck"}, out)
    call(mock, {"structure": out / "structure", "impact": out / "impact"}, out, {"rows_hz": 500.0})


def in_the_film(course: Course, told: Impact, measured: Impact) -> Course:
    """The course where the filmed car drives: it stands on the floor, looks the same way, and at t = 0 its foremost point is at the face of the
    wall, which may lean a little."""
    there, wall = measured.T_world_car, np.asarray(measured.obstacle.T_world)
    turn = geom.quat_to_mat(geom.rotvec_to_quat([0.0, 0.0, np.arctan2(there[1, 0], there[0, 0])]))
    place = geom.pose_to_mat([there[0, 3], there[1, 3], 0.0], geom.mat_to_quat(turn)) @ geom.invert(told.T_world_car)
    at_touch = geom.transform(place, course.nodes(0.0))
    into, ahead = ((at_touch - wall[:3, 3]) @ wall[:3, 0]).max(), turn[:, 0]
    place[:3, 3] -= into / (ahead @ wall[:3, 0]) * ahead
    move = np.stack([np.rint(row @ turn.T).astype(np.int16) for row in course.move])
    return replace(course, x0=geom.transform(place, course.x0).astype(np.float32), move=move)


def dress(inputs: Path, look: Path) -> None:
    from real2sim.car.look.modules import skin

    facts = tomllib.loads(Path(LOOK).read_text())["facts"]
    what = {name: inputs / name for name in ("structure", "course")}
    print(call(skin, what, inputs, {name: facts[name] for name in skin.params if name in facts}).notes)
    shutil.copytree(look, inputs / "appearance")


def computed(inputs: Path) -> list[int]:
    """The pictures of the films that the course reaches."""
    end, impact = Course.load(inputs / "course").t[-1], Impact.load(inputs / "impact")
    return [n for n in range(0, PICTURES, EVERY) if impact.since(n / RATE) <= end]


def draw(inputs: Path, out: Path, k: int, n: int) -> None:
    from real2sim.render.modules import crash_frames, plain_frames

    pick = {"pick": computed(inputs)[k::n]}
    for view, (camera, dress) in VIEWS.items():
        what = {name: inputs / name for name in ("course", "impact")} | {"camera": inputs / camera}
        if view == "right_drawn" and (inputs / "appearance").exists():
            what |= {name: inputs / name for name in ("skin", "appearance")}
            notes = call(crash_frames, what, out / view, pick | {"samples": SKIN_SAMPLES, "quick": True}).notes
        else:
            want = pick | {"dress": dress, "samples": SAMPLES, "exposure_s": EXPOSURE}
            notes = call(plain_frames, what | {"structure": inputs / "structure"}, out / view, want).notes
        print(view, notes["frames"], "pictures,", notes["seconds_per_frame"], "s each", flush=True)
        shutil.rmtree(out / view / "_scratch")


def film(inputs: Path, drawn: Path, out: Path) -> None:
    from real2sim.evaluate.modules import views

    what = {"impact": inputs / "impact", "course": inputs / "course"}
    for name, path in zip(FILMS, fetched(*FILMS.values())):
        camera = Camera.load(inputs / name)
        timed = media.timed(path, out.parent / f"{name}.mp4")  # the laboratory's files have no time stamps
        what[name] = Clip(timed, camera.size, camera.t, view=name).save(out / name)
    for view in VIEWS:
        what[view] = joined([Frames.load(part) for part in sorted(drawn.glob(f"*/{view}/frames"))], out / view)
    said = [] if Course.load(inputs / "course").made_up else ABOUT
    said = said + [IN_ITS_SKIN] * (inputs / "appearance").exists()
    there = computed(inputs)
    want = {
        "crops": CROPS,
        "event": [5, there[-1]],
        "sheet": [n for n in SHEET if n in there],
        "credit": CREDIT,
        "about": said,
    }
    call(views, what, out, want)


def joined(parts: list[Frames], out: Path) -> Path:
    """The pictures of all parts in the order of their times."""
    images = out / "images"
    images.mkdir(parents=True)
    every = sorted((t, Path(part.images) / f"{k:06d}.png") for part in parts for k, t in enumerate(part.t))
    for k, (_, picture) in enumerate(every):
        shutil.copy(picture, images / f"{k:06d}.png")
    seconds = float(np.average([part.seconds_per_frame for part in parts], weights=[len(part.t) for part in parts]))
    one, t = parts[0], np.array([t for t, _ in every])
    shares = {name: float(np.mean([getattr(part, name) for part in parts])) for name in ("plate_share", "relit_share")}
    made = replace(one, images=images, t=t, seconds_per_frame=seconds, **shares)
    return made.save(out / "frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    every = {
        "given": ["out"],
        "dress": ["inputs", "look"],
        "draw": ["inputs", "out"],
        "film": ["inputs", "drawn", "out"],
    }
    for name, places in every.items():
        one = parts.add_parser(name)
        for place in places:
            one.add_argument(place, type=Path)
        if name == "given":
            one.add_argument("made", type=Path, nargs="*")
        if name == "draw":
            one.add_argument("k", type=int)
            one.add_argument("n", type=int)
    asked = vars(parser.parse_args())
    {"given": given, "dress": dress, "draw": draw, "film": film}[asked.pop("part")](**asked)


if __name__ == "__main__":
    main()
