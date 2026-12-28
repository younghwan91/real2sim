"""A computed crash as films beside the real ones, drawn by many free runners at once. `.github/workflows/film.yml` calls the three parts:

crash_film.py given OUT [FROM]       what the others need. FROM holds `structure`, `impact` and `course`; without it the made-up crash
crash_film.py draw GIVEN OUT K N     every N-th picture of every view, from the K-th on
crash_film.py film GIVEN DRAWN OUT   puts the pictures of all folders in DRAWN together and lays them beside the recordings
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from real2sim.contract import Archive, Camera, Clip, Frames, call, media
from real2sim.core import clips

CLIP = "nhtsa-yaris-5677"
MODEL = "2010-toyota-yaris-coarse-v1l.zip"
FILMS = {"right": "films/v05677C013.avi", "below": "films/v05677C008.avi"}
VIEWS = {"right_drawn": ("right", "car"), "below_drawn": ("below", "car"), "steel": ("right", "strain")}
CROPS = {
    "right": [4, 4, 1528, 972],
    "below": [2, 14, 1500, 810],
}  # without the edges of the films and what is written into them
PICTURES = 151  # of the films: 20 ms before the laboratory's trigger and 130 after it
EXPOSURE = 0.00097  # s, as long as the smear of what stands on the car's door
SAMPLES = 8
SHEET = [10, 25, 35, 45, 60, 80, 100, 140]
CREDIT = "Real film: NHTSA test 5677, public domain. Car model: CCSA, George Mason University, for FHWA"


def fetched(*names: str) -> list[Path]:
    wanted = [file for file in clips.files(CLIP) if file.name in names]
    if problems := clips.fetch(wanted):
        raise SystemExit("; ".join(problems))
    return [next(file.path for file in wanted if file.name == name) for name in names]


def given(out: Path, made: Path | None) -> None:
    """The cameras lie in `work` until a step finds them."""
    for name in FILMS:
        shutil.copytree(Path("work") / name, out / name)
    if made:
        for name in ("structure", "impact", "course"):
            shutil.copytree(made / name, out / name)
        return
    from real2sim.car.modules import read
    from real2sim.crash.modules import mock

    Archive(fetched(MODEL)[0]).save(out / "deck")
    call(read, {"deck": out / "deck"}, out)
    shutil.copytree("work/impact", out / "impact")
    call(mock, {"structure": out / "structure", "impact": out / "impact"}, out, {"rows_hz": 500.0})


def draw(inputs: Path, out: Path, k: int, n: int) -> None:
    from real2sim.render.modules import plain_frames

    for view, (camera, dress) in VIEWS.items():
        what = {name: inputs / name for name in ("structure", "course", "impact")} | {"camera": inputs / camera}
        want = {"pick": list(range(PICTURES))[k::n], "dress": dress, "samples": SAMPLES, "exposure_s": EXPOSURE}
        notes = call(plain_frames, what, out / view, want).notes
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
    want = {"crops": CROPS, "event": [5, PICTURES - 1], "sheet": SHEET, "credit": CREDIT}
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
    return Frames(images, one.size, t, one.mode, renderer=one.renderer, seconds_per_frame=seconds).save(out / "frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    for name, places in (("given", ["out"]), ("draw", ["inputs", "out"]), ("film", ["inputs", "drawn", "out"])):
        one = parts.add_parser(name)
        for place in places:
            one.add_argument(place, type=Path)
        if name == "given":
            one.add_argument("made", type=Path, nargs="?")
        if name == "draw":
            one.add_argument("k", type=int)
            one.add_argument("n", type=int)
    asked = vars(parser.parse_args())
    {"given": given, "draw": draw, "film": film}[asked.pop("part")](**asked)


if __name__ == "__main__":
    main()
