"""A computed crash as films beside the real ones, drawn by many free runners at once. `.github/workflows/film.yml` calls the parts:

crash_film.py given OUT [FROM]       what the others need. FROM holds `structure`, `impact` and `course`, and `skin` and `ride` of the riders when somebody
                                     sits in the car, and `haze`, the smoke of the airbags; without it the made-up crash
crash_film.py dress GIVEN NAME=LOOK  the car's skin with the breaks of this course, how its door mirrors fold, and the `appearance` in LOOK for the camera
                                     NAME, one or more.
                                     A camera without one shows the car in plain colours
crash_film.py draw GIVEN OUT K N     every N-th picture of every view, from the K-th on
crash_film.py film GIVEN DRAWN OUT   puts the pictures of all folders in DRAWN together and lays them beside the recordings
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np

from real2sim.contract import (
    Appearance,
    Archive,
    Camera,
    Clip,
    Course,
    Frames,
    Haze,
    Impact,
    Material,
    Structure,
    call,
    media,
)
from real2sim.core import clips

CLIP = "nhtsa-yaris-5677"
MODEL = "2010-toyota-yaris-coarse-v1l.zip"
FILMS = {"right": "films/v05677C013.avi", "below": "films/v05677C008.avi"}
VIEWS = {"right_drawn": ("right", "car"), "below_drawn": ("below", "car"), "steel": ("right", "strain")}
LOOK = "recipes/looks/yaris-5677.toml"
# x, y, width and height. From the tail at the touch to the wall's edge and from the boxes on the roof to the floor; from below the front half
CROPS = {"right": [4, 292, 1500, 568], "below": [402, 14, 1100, 810]}
CLEAR = {"right": [0, 196, 1536, 776]}  # below the lamps and above what is written into the film
RATE = 1000.0  # pictures a second
PICTURES = 343  # of the films, if the course goes on for so long: 21 ms before the first touch and 0.32 s after it
EVENT = [
    5,
    130,
]  # pictures that the film shows slowly; of those after them fewer are drawn, because it goes on faster there
AFTER = {"right_drawn": 2, "below_drawn": 4, "steel": 0}  # only every so many of them, 0: none
EVERY = int(os.environ.get("EVERY", "1"))  # only every so many of them, to rehearse
EXPOSURE = 0.00097  # s, as long as the smear of what stands on the car's door
SAMPLES, SKIN_SAMPLES = 16, 32  # rays per pixel, in plain colours and in the car's own skin
SHEET = [10, 30, 50, 70, 90, 110, 130, 150, 198, 250, 302, 342]
CREDIT = "Real film: NHTSA test 5677, public domain. Car model: CCSA, George Mason University, for FHWA"
ABOUT = [
    "One run of OpenCourant from the first touch on; nothing in its motion comes from the film.",
    "The car as its makers published it, at their stance and at the test's speed; one of three readings of the model, chosen without the film; "
    + "nothing fitted.",
]
SECOND_RUN = "Dummies, belts and airbags were computed in a second run inside the moving cabin."
IN_ITS_SKIN, WITH_THEM = (
    f"Hall and lamps are taken from the film, {what} drawn." for what in ("the car is", "car and riders are")
)
COVERS, UNFOLDS = (
    ("steeringcolmairbagcover", "dashairbagframe"),
    0.0036,
)  # s from the firing to the first gas in the bags
OPENED = "the steel below the outer panels"
WITH_RIDERS = "the riders, their belts and airbags inside the steel"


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
        course = Course.load(first["course"])
        course = course if course.told else replace(course, told=Impact.load(first["impact"]).plain())
        if measured.since(0.0) - EXPOSURE < course.t[0]:  # an engine may begin at the touch
            before = np.arange(-0.03, course.t[0], 1 / RATE)
            course = course.with_run_up(Structure.load(out / "structure"), course.impact, before)
        if riders := next((place for place in made if (place / "ride").exists()), None):
            ride = Course.load(riders / "ride")
            ride.into(measured, within=course).save(out / "ride")
            shutil.copytree(riders / "skin", out / "riders")
            course = opened(course, Structure.load(out / "structure"), ride.settings["fires_s"] + UNFOLDS)
        course.into(measured).save(out / "course")
        if smoke := next((place / "haze" for place in made if (place / "haze").exists()), None):
            shutil.copytree(smoke, out / "haze")
        return
    from real2sim.car.modules import read
    from real2sim.crash.modules import mock

    Archive(fetched(MODEL)[0]).save(out / "deck")
    call(read, {"deck": out / "deck"}, out)
    call(mock, {"structure": out / "structure", "impact": out / "impact"}, out, {"rows_hz": 500.0})


def opened(course: Course, structure: Structure, t: float) -> Course:
    """The same without the covers of the airbags from the time `t` on: the model of the car keeps them shut, and the bags would come through."""
    shut = np.array([part.name.lower() in COVERS for part in structure.parts])[structure.shell_part]
    return replace(course, gone=np.where(shut, np.minimum(course.gone, np.float32(t)), course.gone))


def dress(inputs: Path, looks: list[str]) -> None:
    from real2sim.car.look.modules import skin

    facts = tomllib.loads(Path(LOOK).read_text())["facts"]
    what = {name: inputs / name for name in ("structure", "course")}
    print(call(skin, what, inputs, {name: facts[name] for name in skin.params if name in facts}).notes)
    for look in looks:
        camera, _, folder = look.partition("=")
        made = Appearance.load(folder)
        replace(made, materials=made.materials | taped(made) | riders("film")).save(look_of(inputs, camera))
    Appearance(materials=riders("photograph")).save(look_of(inputs, "steel"))
    from real2sim.debris.modules import mirrors  # last, because everything else goes on without it

    print(call(mirrors, {name: inputs / name for name in ("skin", "course", "impact")}, inputs).notes)


def taped(look: Appearance) -> dict[str, Material]:
    """The tape on the pillar between the windows: at 21 ms before the touch it is 0.074 in linear light in the film and 0.122 in our drawing."""
    tape = look.materials.get("car/black")
    return {"car/black": replace(tape, base_color=[0.58 * share for share in tape.base_color])} if tape else {}


def riders(where: str) -> dict[str, Material]:
    """What they look like: under the lamps of the hall, as read off the film before the first touch and off what bags are made of; and in white
    light, as the laboratory photographed them."""
    from real2sim.riders.paint import PAINTS

    colors = json.loads((Path("work") / "riders.json").read_text())[where]
    return {f"riders/{name}": paint.material(colors.get(name)) for name, paint in PAINTS.items()}


def look_of(inputs: Path, camera: str) -> Path:
    return inputs / f"look-{camera}"


def computed(inputs: Path) -> list[int]:
    """The pictures of the films that the course reaches."""
    end, impact = Course.load(inputs / "course").t[-1], Impact.load(inputs / "impact")
    return [n for n in range(0, PICTURES, EVERY) if impact.since(n / RATE) <= end]


def wanted(view: str, there: list[int]) -> list[int]:
    """Those that the film shows of one view."""
    return [n for n in there if n <= EVENT[1] or (AFTER[view] and (n - EVENT[1]) % AFTER[view] == 0)]


def draw(inputs: Path, out: Path, k: int, n: int) -> None:
    from real2sim.render.modules import crash_frames, plain_frames

    there, right = computed(inputs), look_of(inputs, "right")
    ride = {name: inputs / name for name in ("riders", "ride")} if (inputs / "ride").exists() and right.exists() else {}
    loose, haze = ({name: inputs / name} if (inputs / name).exists() else {} for name in ("loose", "haze"))
    for view, (camera, dress) in VIEWS.items():
        what = {name: inputs / name for name in ("course", "impact")} | {"camera": inputs / camera}
        if not (pick := {"pick": wanted(view, there)[k::n]})["pick"]:
            continue
        what |= ride if camera == "right" else {}  # from below nobody sees them
        if dress == "car" and look_of(inputs, camera).exists():
            what |= {"skin": inputs / "skin", "appearance": look_of(inputs, camera)} | loose
            what |= haze if camera == "right" else {}
            notes = call(crash_frames, what, out / view, pick | {"samples": SKIN_SAMPLES, "quick": True}).notes
        else:
            what |= {"appearance": look_of(inputs, "steel")} if ride and camera == "right" else {}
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
    riders, looks = (inputs / "ride").exists(), any(look_of(inputs, camera).exists() for camera in FILMS)
    said = [] if Course.load(inputs / "course").made_up else ABOUT + [SECOND_RUN] * riders
    for view in VIEWS:
        parts = [Frames.load(part) for part in sorted(drawn.glob(f"*/{view}/frames"))]
        what[view] = joined(
            parts, out / view, [] if said else parts[0].about
        )  # ours, and not the words that came with the pictures
    said = said + [WITH_THEM if riders else IN_ITS_SKIN] * looks
    said += [Haze.load(inputs / "haze").source["about"]] if (inputs / "haze").exists() else []
    there = computed(inputs)
    want = {
        "crops": CROPS,
        "clear": CLEAR,
        "event": EVENT,
        "sheet": [n for n in SHEET if n in wanted("below_drawn", there)],
        "opened": WITH_RIDERS if riders else OPENED,
        "credit": CREDIT,
        "about": said,
    }
    call(views, what, out, want)


def joined(parts: list[Frames], out: Path, about: list[str]) -> Path:
    """The pictures of all parts in the order of their times."""
    images = out / "images"
    images.mkdir(parents=True)
    every = sorted((t, Path(part.images) / f"{k:06d}.png") for part in parts for k, t in enumerate(part.t))
    for k, (_, picture) in enumerate(every):
        shutil.copy(picture, images / f"{k:06d}.png")
    seconds = float(np.average([part.seconds_per_frame for part in parts], weights=[len(part.t) for part in parts]))
    one, t = parts[0], np.array([t for t, _ in every])
    shares = {name: float(np.mean([getattr(part, name) for part in parts])) for name in ("plate_share", "relit_share")}
    made = replace(one, images=images, t=t, seconds_per_frame=seconds, about=about, **shares)
    return made.save(out / "frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    every = {
        "given": ["out"],
        "dress": ["inputs"],
        "draw": ["inputs", "out"],
        "film": ["inputs", "drawn", "out"],
    }
    for name, places in every.items():
        one = parts.add_parser(name)
        for place in places:
            one.add_argument(place, type=Path)
        if name == "given":
            one.add_argument("made", type=Path, nargs="*")
        if name == "dress":
            one.add_argument("looks", nargs="+", metavar="NAME=LOOK")
        if name == "draw":
            one.add_argument("k", type=int)
            one.add_argument("n", type=int)
    asked = vars(parser.parse_args())
    {"given": given, "dress": dress, "draw": draw, "film": film}[asked.pop("part")](**asked)


if __name__ == "__main__":
    main()
