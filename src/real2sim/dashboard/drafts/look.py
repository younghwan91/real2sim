"""The first look at a film, in a process of its own: whether it can be used, what moves in it, and a picture of everything.

    python -m real2sim.dashboard.drafts.look FOLDER

It reads FOLDER/about.json and what somebody has said about the part to use, and writes FOLDER/found.json anew after every step, so that the page shows each
answer as soon as it is there. The checks are those of `intake` and `ingest`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import math
import os
import resource
import shutil
import sys
import tomllib
import uuid
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from ...contract import Refused, media
from ...ingest import checks
from ...ingest.modules import STILL
from ...intake.event import LEAST_THING, Event, Thing, find_event
from ...intake.film import Film, open_film
from ...intake.names import ids, word
from ...intake.places import ALIKE, CHANGED, alike, far, new_places, opened, times
from ...intake.places import LEAST as LEAST_PX
from ...register.fit import Picture
from ...register.wall import foot_line
from ...synth.cache import cached
from ...synth.truth import Truth
from .. import media as films
from ..notes import read, write
from . import common, drawn, ends, film, recipes, sheet, takes, things
from .takes import LEAST

SHORT_SIDE = 720  # px of the raster on which everything is measured, as in `ingest.clip`
CORES = 4  # so that the computer stays usable meanwhile
LONG_S = 12.0  # of a longer film only the part is used in which something happens
LONGEST_S = 180.0
MOST_BYTES = 8 * 2**30  # of memory; a film of twelve seconds with 60 pictures each takes half of it
BROKE = {"stage": "over", "refused": {"code": "look_broke", "detail": "", "of": "film"}}
EXPOSURE_S, READOUT_S = 1 / 60, 0.02  # what a phone does indoors, a guess: nothing in the file says it
WIDTH_35MM, LENS_SIGMA = 36.0, 0.03  # of such a film; a phone that steadies its video cuts a little off
PAGE_CRF = 20  # of the film that the page shows while somebody looks for a moment
EVEN_S = 1.0, 1.5, 0.5  # after so long a turntable turns evenly; the first is the best guess
BEFORE_HIT_S = 0.5  # so long the stick has to be seen turning before it hits something
ENDS = 5  # pictures at either end that show what was there first and what is there last
SAME_SIZE = 0.4, 2.5  # a thing that has come nearer or gone away covers so much of what it covered before
SET_GOING = {"hand", "already_moving"}  # refusals of the finder that are about who has set it all going
LOOKS = 12  # pictures in which `ingest.clip` looks whether the camera stands still
WOOD = (8, 48), 0.18  # hue in degrees and least saturation of a table that is probably of wood

Found = dict[str, Any]


def look(folder: Path) -> None:
    """Everything that a program can find out about the film in this folder."""
    about = read(folder / "about.json")
    video = folder / about["video"]
    part = read(folder / "said.json", {}).get("part")
    found: Found = {"stage": "drawing", "refused": None, "part": part, "pieces": [], "preview": False}
    write(folder / "found.json", found)
    truth = _example() if about["name"] is None else None
    if truth:
        shutil.copyfile(truth.dir("clip") / "clip.mp4", video)
        found["known"] = {"size_m": drawn.known_size(truth)}
    found["stage"] = "opening"
    try:
        seen = _opened(video, folder, found, part)
    except Refused as refusal:
        found |= {"stage": "over", "refused": {"code": refusal.code, "detail": refusal.detail, "of": "film"}}
        return write(folder / "found.json", found)
    write(folder / "found.json", found | {"stage": "looking"})
    event = late = None
    try:
        event = drawn.event(truth, seen) if truth else _event(seen)
        late = _begun_late(seen, event)
    except Refused as refusal:
        if refusal.code in SET_GOING and takes.chains()[-1].several:  # which does not mind who has set it all going
            event = ends.by_both_ends(seen)
        if event is None:
            found["refused"] = {"code": refusal.code, "detail": refusal.detail, "of": "event"}
        elif refusal.code == "hand":
            found["changes"].append("hand")
    if late:
        begin, event = late
        seen = dataclasses.replace(seen, first=seen.first + begin, frames=seen.frames[begin:], small=seen.small[begin:])
        found |= {"first": found["first"] + begin, "count": len(seen.frames), "late_s": round(begin / seen.fps, 1)}
        found["changes"].append("late")
    media.write_image(folder / "frame-0.jpg", np.ascontiguousarray(seen.frames[0]))
    moves = _moves(seen, event)
    found |= _happens(event, seen) | {"ground": _ground(seen, moves)}
    found["sheet"] = _sheet(seen, moves, found.get("focal_px"))
    found["pieces"] = _pieces(folder, seen, event)
    write(folder / "found.json", found | {"stage": "over"})
    films.encode(
        seen.frames[: found["count"]], Fraction(seen.fps).limit_denominator(1001), folder / "film.mp4", PAGE_CRF
    )
    write(folder / "found.json", found | {"stage": "over", "preview": True})
    if not about["job"]:  # else a run may read them
        for other in set(folder.glob("clip-*.mp4")) - {folder / found["clip"]}:
            other.unlink()


def _example() -> Truth:
    """The drawn film that `example.toml` makes as well, from the first look on this computer on."""
    params = tomllib.loads(recipes.EXAMPLE.read_text())["steps"]["truth"]["params"]
    return cached(params["scene"], size=tuple(params["size"]), views=())


def _opened(video: Path, folder: Path, found: Found, part: film.Part | None) -> Film:
    """The film as the pipeline sees it. Fills in what is known about it on the way."""
    its = film.about(video)
    found |= {"seconds": round(its.seconds, 2), "fps": round(its.fps, 2), "width": its.width, "height": its.height}
    size = checks.working_size(its.width, its.height, SHORT_SIDE)
    film.first_picture(video, size, folder / "first.jpg")
    found["size"] = list(size)
    if lens := film.focal_length(video):
        focal = lens / WIDTH_35MM * max(size)
        found["focal_px"] = [round(focal, 1), round(LENS_SIGMA * focal, 1)]
    found["shutter"] = {"exposure_s": round(min(EXPOSURE_S, 0.5 / its.fps), 4), "readout_s": READOUT_S}
    write(folder / "found.json", found)
    if its.seconds > LONGEST_S and not part:
        raise Refused("too_long", f"it lasts {its.seconds:.0f} s, and {LONGEST_S:.0f} s are the most")
    if its.seconds > LONG_S or part:
        found["part"] = list(part or film.busiest(film.glance(video)))
    write(folder / "found.json", found | {"stage": "reading"})
    usable = film.usable(video, folder, found["part"] and tuple(found["part"]))
    seen = open_film(usable.film)
    _stands_still(seen)
    found |= {
        "changes": usable.changes,
        "fps": round(seen.fps, 2),  # some of the pictures may be left out
        "clip": usable.clip.name,
        "first": usable.first + seen.first,  # of the clip's pictures; everything below counts from it
        "count": len(seen.frames),
        "size": list(seen.size),
        "camera_moves_px": seen.facts["camera_moves_px"],
    }
    return seen


def _stands_still(seen: Film) -> None:
    """The question of `ingest.clip`, the first step of a run: better asked now than after all others are answered."""
    picks = np.unique(np.linspace(1, len(seen.frames) - 1, LOOKS).astype(int))
    moves = float(np.nanmax(checks.camera_motion(seen.frames, picks), initial=0))
    if moves > STILL:
        raise Refused("moving_camera", f"the background moves by {moves:.1f} px")


def _begun_late(seen: Film, event: Event) -> tuple[int, Event] | None:
    """Somebody has switched the turntable on after the camera. Then the finder takes the stick for a thing that something has pushed, and a chain
    wants what pushes to move from the first picture on. So the film is used from when it turns: that picture, and what happens from there on."""
    if any(thing.role == "driver" for thing in event.things) or len(event.things) < 2:
        return None
    turns, pushed = sorted(event.things, key=lambda thing: thing.first)[:2]
    if turns.hidden:
        return None  # it has rolled in
    starts, hit = turns.first, pushed.first
    for wait in EVEN_S:  # not from every picture does the finder see it turn
        begin = starts + round(wait * seen.fps)
        if hit - begin < BEFORE_HIT_S * seen.fps:
            continue
        with contextlib.suppress(Refused):
            later = dataclasses.replace(seen, small=seen.small[begin:])
            again = _rolled_in(later, find_event(later.small, seen.fps))
            if [thing.role for thing in again.things].count("driver") == 1 and len(again.things) == len(event.things):
                return begin, again
    return None


def _event(seen: Film) -> Event:
    """What the finder says. It goes by the last picture, and what has come in may have been taken away by then; that it was seen lying still before
    is enough."""
    event = _rolled_in(seen, find_event(seen.small, seen.fps))
    came = [thing for thing in event.things if thing.hidden]
    if all(thing.fate != "gone" for thing in came) or not takes.chains()[-1].several:
        return event
    return ends.by_both_ends(seen, len(came)) or event


def _rolled_in(seen: Film, event: Event) -> Event:
    """What moves from the first picture on and has a place of its own in the last one was moved by no motor: it is a thing like the others, only that
    there is no moment before it in which all is still."""
    film = seen.small[: event.count]
    if any((far(now, then) > ALIKE).sum() > LEAST_PX for now, then in itertools.pairwise(film[-ENDS - 1 :])):
        return event  # it goes on until the end
    first, last = (np.median(part, 0).astype(np.uint8) for part in (film[:ENDS], film[-ENDS:]))
    changed = opened(far(first, last) > CHANGED)
    lying = new_places(last, changed, times(film, first, last, changed)[1], seen.fps)

    def lies(thing: Thing) -> bool:
        least, most = SAME_SIZE
        sizes = [place.mask.sum() for place in lying if alike(place.color, thing.color)]
        return any(size > LEAST_THING and least < size / thing.mask.sum() < most for size in sizes)

    rolled = [thing.role == "driver" and lies(thing) for thing in event.things]
    if not any(rolled):
        return event
    things = [
        dataclasses.replace(thing, role="dynamic", hidden=thing.cut > 0) if free else thing
        for thing, free in zip(event.things, rolled, strict=True)
    ]
    return dataclasses.replace(event, things=things, still=(0, 0))


def _happens(event: Event | None, seen: Film) -> Found:
    """When what happens, in pictures of the used part. Without an event: the whole film, and somebody has to say it."""
    if event is None:
        return {"still": None, "rest": None, "event": None}
    pushed = [thing for thing in event.things if thing.role != "driver"]
    begin, rest = min(thing.first for thing in pushed), event.rest
    if rest is None and event.count - event.end >= LEAST and all(thing.fate != "moves" for thing in pushed):
        rest = event.end, event.count  # shorter than the finder would like it, and long enough to be measured
    return {
        "count": event.count,
        "still": list(event.still),
        "rest": rest and list(rest),
        "event": [begin, event.end],
        "lasts_s": round((event.end - begin) / seen.fps, 2),
    }


def _pieces(folder: Path, seen: Film, event: Event | None) -> list[Found]:
    """What moves, each with a mask, an outline and a picture; what is too small to be measured as well, marked as such."""
    moving = [(name, thing.mask, thing.frame) for name, thing in zip(ids(event.things), event.things)] if event else []
    small = [(f"speck_{n}", mask, 0) for n, (_, mask) in enumerate(event.left_out, 1)] if event else []
    np.savez_compressed(folder / "pieces.npz", **{name: mask for name, mask, _ in moving + small})
    for frame in {frame for *_, frame in moving} - {0}:
        media.write_image(folder / f"frame-{frame}.jpg", np.ascontiguousarray(seen.frames[frame]))
    rows = []
    for (name, mask, frame), thing in zip(moving + small, [*(event.things if event else ()), *(None for _ in small)]):
        bare = seen.frames[0] if thing and (thing.hidden or thing.role == "driver") and frame else None
        fine = things.refined(seen.frames[frame], mask, bare)
        if things.shape(mask) == "sphere" != things.shape(fine):
            fine = mask  # a fast ball is pale on one side, and there the picture says that it ends
        made = things.cut(seen.frames[frame], fine)
        write_picture(folder / f"{name}.png", made.picture)
        colour = thing.color if thing else np.median(seen.small[0][mask], 0)
        rows.append(
            {
                "id": name,
                "frame": frame,
                "begins": thing.first if thing else None,  # to move
                "box": made.box,
                "outline": made.outline,
                "colour": word(colour),
                "shape": things.shape(fine),
                "role": thing.role if thing else "dynamic",
                "small": thing is None,
                "comes_later": bool(thing and thing.hidden),
                "alone": ends.alone_from(seen.small, thing) if thing and thing.hidden else None,  # from this picture on
                "gone": bool(thing and thing.fate == "gone"),  # at the end
                "many_colours": bool(thing and len(thing.paints) > 1),
                "cut_off": bool(thing and thing.cut and thing.role != "driver"),
                "picture": f"{name}.png",
            }
        )
    return rows


def cut_out(folder: Path, entry: Found, found: Found) -> Found:
    """An entry of the list of things with an outline and a picture of its own: of pieces that somebody has joined, or of a box that somebody has
    drawn. Pieces that are seen in different pictures are shown in that of the largest."""
    rows = {piece["id"]: piece for piece in found["pieces"] if piece["id"] in entry.get("pieces", ())}
    with np.load(folder / "pieces.npz") as kept:
        masks = {name: kept[name] for name in rows}
    frame = rows[max(masks, key=lambda name: masks[name].sum())]["frame"] if masks else entry.get("frame", 0)
    picture = _picture(folder, found, frame)
    if masks:
        mask = things.refined(
            picture, np.any([mask for name, mask in masks.items() if rows[name]["frame"] == frame], 0)
        )
    else:
        mask = things.in_box(picture, entry["box"])
    made, name = things.cut(picture, mask), f"{entry['id']}-{uuid.uuid4().hex[:8]}.png"
    write_picture(folder / name, made.picture)
    its = {"frame": frame, "outline": made.outline, "picture": name, "shape": things.shape(mask)}
    return its | {"colour": word(np.median(picture[mask], 0)), "box": made.box} | entry


def on_its_edges(folder: Path, found: Found, ruler: Found, before: Found | None) -> Found:
    """A sheet of paper whose corners somebody has pointed at, with its corners where its edges meet in the picture and its sides in their order. Whoever
    then moves one of them a little has the last word."""
    px, last = ruler["px"], before["px"] if before and before.get("by") == "edges" else []
    if px == last:
        return before
    if last and max(map(math.dist, px, last)) < sheet.REACH * found["size"][0]:
        return ruler
    at = sheet.refined(_picture(folder, found, 0), px)
    if at is None:
        return ruler
    sides = sheet.laid(at, ruler["m"], tuple(found["size"]), found.get("focal_px") or ())
    return ruler | {"px": at.round(2).tolist(), "m": list(sides), "by": "edges"}


def _picture(folder: Path, found: Found, frame: int) -> np.ndarray:
    """(H, W, 3) uint8: one of the used part. The page gets it as well."""
    file = folder / f"frame-{frame}.jpg"
    if not file.exists():
        at = found["first"] + frame
        [picture] = media.read_video(folder / found["clip"], tuple(found["size"]), at, at + 1)
        media.write_image(file, np.ascontiguousarray(picture))
    return media.read_image(file)


def _moves(seen: Film, event: Event | None) -> np.ndarray:
    """(H, W) bool: what of the first picture belongs to something that moves later."""
    taken = np.zeros(seen.small.shape[1:3], np.uint8)
    for thing in event.things if event else ():
        taken |= thing.mask.astype(np.uint8) if thing.frame == 0 else 0
    return cv2.resize(taken, seen.size, interpolation=cv2.INTER_NEAREST) > 0


def _sheet(seen: Film, moves: np.ndarray, focal_px: list[float] | None) -> Found | None:
    """A sheet of paper that lies there, if the program sees one: the page then asks whether it is one."""
    its = sheet.found(np.array(seen.frames[0]), list(common.SHEETS.values()), moves, focal_px or ())
    if its is None:
        return None
    corners, sides = its
    kind = next(name for name, size in common.SHEETS.items() if size == sides)
    return {"of": kind, "px": corners.round(2).tolist()}


def _ground(seen: Film, taken: np.ndarray) -> Found:
    """What the things stand on, guessed from its colour, and the line above them that may be the foot of a wall, as `register.solve`
    will look for it. `taken`: what belongs to them."""
    first = np.array(seen.frames[0])
    below = np.s_[round(0.6 * len(first)) :]
    hue, saturation, _ = np.moveaxis(cv2.cvtColor(first[below], cv2.COLOR_RGB2HSV)[~taken[below]], -1, 0)
    (low, high), least = WOOD
    wooden = low <= 2 * np.median(hue) <= high and np.median(saturation) / 255 >= least
    line = foot_line(Picture(first, seen.size), SimpleNamespace(size=seen.size), taken)
    if line is not None and taken.any() and line[:, 1].mean() > np.flatnonzero(taken.any(1)).max():
        line = None  # a grain of the table in front of the things
    return {"material": "wood" if wooden else "laminate", "wall": None if line is None else line.round(1).tolist()}


# --- its files --------------------------------------------------------------------------------------


def write_picture(file: Path, picture: np.ndarray) -> None:
    """(H, W, 4) uint8 as PNG."""
    done, coded = cv2.imencode(".png", cv2.cvtColor(picture, cv2.COLOR_RGBA2BGRA))
    assert done
    file.write_bytes(coded.tobytes())


def main(folder: Path) -> None:
    """What breaks it, such as a file that is not what it says, is an answer as well."""
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-CORES:])
    resource.setrlimit(resource.RLIMIT_DATA, (MOST_BYTES, MOST_BYTES))
    try:
        look(folder)
    except BaseException:
        write(folder / "found.json", read(folder / "found.json", {"pieces": []}) | BROKE)
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]))
