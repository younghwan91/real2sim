"""A new video: what is checked at once, what was found in it, what somebody has answered, and the recipe that comes out.

    runs/drafts/<id>/about.json    the video's name, the how manieth of this name it is, when it came, and the job that was started with it last
                     video.*       as it was given; clip-*.mp4 is what had to be made of it for the run, film.mp4 the used part for the page
                     found.json    what `look` has found, with frame-*.jpg and a picture of every thing
                     said.json     what somebody has answered
                     <id>.toml     the recipe

The folder is all there is to a draft: it can be left at any time and gone on with later, by another server as well.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import fcntl
import re
import secrets
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from starlette.requests import Request

from ...contract import Refused, media
from ...core import runs
from .. import Trouble, guard, notes
from . import answers, common, draft, film, given, looking, progress, recipes, says, takes
from .look import cut_out, on_its_edges

MOST_BYTES = 2_000_000_000
LONGEST_NAME = 40
KEPT = datetime.timedelta(
    days=1
)  # a copy that nobody can go on with stays so long, for whoever still has its page open
ID = re.compile(r"[A-Za-z0-9-]+-[0-9a-f]{4}")
SHOWN = re.compile(r"film\.mp4|(strip|first|frame-\d+)\.jpg|[a-z0-9_-]+\.png")

# --- coming and going ------------------------------------------------------------------------------


async def receive(name: str, request: Request) -> dict[str, Any]:
    """A video as the body of a request."""
    folder = await asyncio.to_thread(_place, name)
    try:
        video = folder / f"video{_ending(name)}"
        await guard.received(request, video, MOST_BYTES)
        await asyncio.to_thread(film.about, video)  # it runs a program, and nobody shall wait for that
        called = Path(name).stem.strip()[:LONGEST_NAME] or "video"
        return await asyncio.to_thread(_begin, folder, video.name, called)
    except Refused as refusal:
        said = says.refusal(refusal.code, refusal.detail)["say"]
        raise Trouble(415, refusal.code, said["en"], said["ko"]) from None
    finally:
        if not (folder / "about.json").exists():
            await asyncio.to_thread(shutil.rmtree, folder)


def example() -> dict[str, Any]:
    """A drawn film to try it with, which its first look draws."""
    return _begin(_place("example"), "video.mp4", None)


def _sweep() -> None:
    """Videos are large. Of one that cannot be used, and of one that never came in whole, the copy goes after a while."""
    now = datetime.datetime.now(datetime.UTC)
    for folder in _folder("").glob("*"):
        with contextlib.suppress(OSError, ValueError, KeyError):
            old = now - datetime.datetime.fromtimestamp(folder.stat().st_mtime, datetime.UTC) > KEPT
            refused = notes.read(folder / "found.json", {}).get("refused") or {}
            useless = refused.get("of") == "film" and refused["code"] not in draft.ASKS_FOR_A_PART
            if old and ID.fullmatch(folder.name) and (useless or not (folder / "about.json").exists()):
                shutil.rmtree(folder)


def _place(name: str) -> Path:
    _sweep()
    word = "-".join(re.findall("[A-Za-z0-9]+", Path(name).stem))[:24].strip("-") or "video"
    folder = _folder(f"{word}-{secrets.token_hex(2)}")
    folder.mkdir(parents=True)
    return folder


def _ending(name: str) -> str:
    ending = Path(name).suffix.lower()
    return ending if re.fullmatch(r"\.[a-z0-9]{2,5}", ending) else ".mp4"


def _begin(folder: Path, video: str, name: str | None) -> dict[str, Any]:
    now = datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")
    others = (notes.read(other / "about.json", {}) for other in _folder("").glob("*"))
    number = 1 + max((its.get("number", 1) for its in others if its and its["name"] == name), default=0)
    notes.write(folder / "about.json", {"video": video, "name": name, "number": number, "made": now, "job": None})
    return read(folder.name)


def forget(draft_id: str) -> dict[str, Any]:
    """The draft with its video, and the runs that came to nothing. One of which there is a scene has to stay: the scene shows its video."""
    with _alone(draft_id) as folder:
        tried = _runs_of(draft_id)
        if any(_made(run) is not False for run in tried):
            raise Trouble(409, "in_use", "A scene is made of this video.", "이 영상으로 만든 장면이 있습니다.")
        with looking.ended(folder):
            for place in (folder, *tried):
                shutil.rmtree(place)
    return {"id": draft_id}


def _runs_of(draft_id: str) -> list[Path]:
    return [folder for folder in runs().glob(f"{draft_id}-*Z") if folder.is_dir()]


def _made(run: Path) -> bool | None:
    """Whether a run has made a scene; None: it is still at it."""
    from .. import jobs  # which begins a run with a draft, and so knows this package

    if jobs.running(runs()) == run.name:
        return None
    return notes.read(run / "run.json", {}).get("status") == "done"


@contextlib.contextmanager
def _alone(draft_id: str) -> Iterator[Path]:
    """Its folder, which nobody else changes meanwhile, on no other server either."""
    with open(_open(draft_id) / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield _open(draft_id)  # it may have been forgotten while one waited


# --- what the page asks ----------------------------------------------------------------------------


def read(draft_id: str) -> dict[str, Any]:
    folder = _open(draft_id)
    found = looking.found(folder)
    return draft.told(folder, notes.read(folder / "about.json"), found, notes.read(folder / "said.json", {}))


def listed() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Those that can be gone on with, and the videos that cannot be used, each with the reason; the newest first. None whose scene is being made
    or done; `job` is a run of it that came to nothing, and `ended` how: stopped, refused or failed."""
    begun, useless = [], []
    for folder in _folder("").glob("*"):
        with contextlib.suppress(OSError, ValueError, KeyError, Trouble):  # a broken one costs its own line
            its = read(folder.name)
            card = {key: its[key] for key in ("id", "title", "state", "made", "job")} | {
                "picture": its["film"]["first"]
            }
            refused = its["refused"]
            stuck = next((one for one in its["obstacles"] if one["final"]), None)
            if its["job"]:
                if _made(runs() / its["job"]) is not False:
                    continue
                card["ended"] = progress.told(runs() / its["job"], alive=False)["state"]
            if (
                refused
                and (refused.get("final") or not refused["may_go_on"])
                and refused["code"] not in draft.ASKS_FOR_A_PART
            ):
                stuck = refused
            if stuck:
                useless.append(card | {"why": stuck["say"]})
            else:
                begun.append(card | ({"state": "open"} if refused else {}))
    return tuple(sorted(cards, key=lambda card: card["made"], reverse=True) for cards in (begun, useless))


def offers() -> dict[str, Any]:
    """What the page needs before there is a draft: what works today, what can be chosen from, and what somebody can go on with."""
    choices = {
        "shapes": common.SHAPES,
        "materials": common.MATERIALS,
        "grounds": common.GROUNDS,
        "starters": common.STARTERS,
    }
    begun, useless = listed()
    return {
        "drafts": begun,
        "refused": useless,
        "works": takes.works(),
        "takes": takes.rules(),
        "several": takes.chains()[-1].several,
        "offers": choices | {"names": common.NAMES},
    }


def file(draft_id: str, name: str) -> Path:
    """A picture or the film."""
    path = _open(draft_id) / name
    if (
        name in ("strip.jpg", "film.mp4") and not path.exists()
    ):  # most people never look at the strip, nor at a film that was refused
        video = path.parent / notes.read(path.parent / "about.json")["video"]
        with contextlib.suppress(Refused, FileNotFoundError):
            _write_strip(path, video) if name == "strip.jpg" else film.playable(video, path)
    if not SHOWN.fullmatch(name) or not path.is_file():
        raise Trouble(404, "no_such_file", "There is no such file.", "그런 파일이 없습니다.")
    return path


def _write_strip(path: Path, video: Path) -> None:
    part = path.with_name(f"{secrets.token_hex(8)}.jpg")
    media.write_image(part, film.strip(video))
    part.replace(path)


# --- what somebody says ----------------------------------------------------------------------------


def answer(draft_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """One or more answers, see `given`. Another part of the film is looked at from the beginning, and what was said about the first one goes."""
    with _alone(draft_id) as folder:
        found, before = looking.found(folder), notes.read(folder / "said.json", {})
        said = given.taken(found, before, body)
        if said.get("part") != before.get("part"):
            only = {"part": said["part"]} if "part" in said else {}
            looking.again(folder, lambda: notes.write(folder / "said.json", only))
            return read(draft_id)
        if listed := said.get("things", {}).get("list"):
            cut = {_mark(entry): entry for entry in before.get("things", {}).get("list") or ()}
            said["things"] |= {"list": [_shown(folder, found, cut.get(_mark(entry), {}) | entry) for entry in listed]}
        if len(said.get("ruler", {}).get("px", ())) == 4:
            said["ruler"] = on_its_edges(folder, found, said["ruler"], before.get("ruler"))
        notes.write(folder / "said.json", said)
        return read(draft_id)


def _mark(entry: dict[str, Any]) -> tuple[Any, ...]:
    return entry["id"], tuple(entry.get("pieces", ())), tuple(entry.get("box", ())), entry.get("frame", 0)


def _shown(folder: Path, found: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """With a picture, unless it has one already: a single piece brings its own."""
    alone = len(entry.get("pieces", ())) == 1
    return entry if alone or "picture" in entry else cut_out(folder, entry, found)


# --- for the runs ----------------------------------------------------------------------------------


def recipe(draft_id: str, folder: Path) -> Path:
    """The recipe of a draft that is ready, written into the folder of its run: no later answer changes what a run was started with."""
    with _alone(draft_id) as drafted:
        its = read(draft_id)
        if its["state"] != "ready":
            en, ko = "Something is still missing before it can be made.", "만들기 전에 아직 정할 것이 남았습니다."
            raise Trouble(409, "not_ready", en, ko)
        return recipes.write(folder, drafted, _answers(drafted), its["example"])


def began(draft_id: str, job_id: str) -> None:
    """A run was started with this draft."""
    with _alone(draft_id) as folder:
        notes.write(folder / "about.json", notes.read(folder / "about.json") | {"job": job_id})


def title(run_id: str) -> dict[str, str] | None:
    """What a scene is called that was made of a draft; None: it was not. Asked for every run, so it reads a few small files and no more."""
    draft_id = run_id.rpartition("-")[0]
    if not ID.fullmatch(draft_id) or not (folder := _folder(draft_id)).is_dir():
        return None
    name = draft.named(notes.read(folder / "about.json"), _answers(folder).title())
    before = [run for run in _runs_of(draft_id) if run.name < run_id]
    if number := sum(notes.read(run / "run.json", {}).get("status") == "done" for run in before):
        return {"en": f"{name['en']}, scene {number + 1}", "ko": f"{name['ko']}, 장면 {number + 1}"}
    return name


def _answers(folder: Path) -> answers.Answers:
    """While the film is looked at again, there are none."""
    found = notes.read(folder / looking.FOUND, looking.WAITING)
    return answers.Answers(found, notes.read(folder / "said.json", {}) if found["stage"] == "over" else {})


def _open(draft_id: str) -> Path:
    if not ID.fullmatch(draft_id) or not (_folder(draft_id) / "about.json").is_file():
        raise Trouble(404, "no_such_draft", "This video is not here any more.", "이 영상은 더 이상 없습니다.")
    return _folder(draft_id)


def _folder(draft_id: str) -> Path:
    return runs() / "drafts" / draft_id
