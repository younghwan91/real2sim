"""The steps of a screen that no recipe can do, because judges or a human viewer answer in between. See recipes/judge.toml."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from pathlib import Path

from ..contract import Clip, Masks, Report, call
from . import answers, modules, parent, viewer
from .protocol import Pair
from .takes import Take


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m real2sim.judge", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(name: str, do: Callable[[argparse.Namespace], None], text: str) -> argparse.ArgumentParser:
        made = commands.add_parser(name, help=text, description=text)
        made.set_defaults(do=do)
        return made

    deal = command("deal", _deal, "copy the pictures into a neutral folder and print a prompt for each judge")
    for take, end in (("the take that was rendered", ""), ("the other take", "2")):
        for name in ("clip", "masks"):
            deal.add_argument(f"--{name}{end}", type=Path, help=f"{name} of {take}, when the other one was held out")
    collect = command("collect", _collect, "take the answers out of the judges' transcripts")
    collect.add_argument("answers", type=Path, help="where the artifact with the answers goes")
    collect.add_argument("transcripts", nargs="+", metavar="JUDGE=JSONL", help="a second one for a replaced judge")
    for one in (deal, collect):
        one.add_argument("--folder", type=Path, required=True, help="the judges' folder; its path must say nothing")
    read = command("read", _read, "print and keep the verdict: counts, controls, reasons")
    for one in (deal, read):
        one.add_argument("run", type=Path, help="the run that made the pictures, with artifacts/<step>.sheets and .key")
        one.add_argument("--step", default="sheets")
    read.add_argument("answers", type=Path)
    read.add_argument("out", type=Path, help="where the artifact `report` goes")
    gather = command(
        "parent", _parent, "make one artifact of another project's pairs, as input `parent` of judge.sheets"
    )
    gather.add_argument("pairs", type=Path, help="a folder with <name>/{clip, frames, pair.json}")
    gather.add_argument("out", type=Path)
    letters = command("viewer", _viewer, "what the viewer's ten letters say")
    letters.add_argument("key", type=Path, help="the artifact `key` of judge.viewer_video")
    letters.add_argument("letters", help="ten letters, L or R")
    args = parser.parse_args()
    args.do(args)


def _made(args: argparse.Namespace) -> dict[str, Path]:
    return {name: args.run / "artifacts" / f"{args.step}.{name}" for name in ("sheets", "key")}


def _deal(args: argparse.Namespace) -> None:
    sheets, key = (Report.load(path) for path in _made(args).values())
    takes = {}
    if args.clip2:
        moments = [f for window in json.loads(sheets.notes[1])["windows"].values() for f in window]
        given = ((1, args.clip, args.masks), (2, args.clip2, args.masks2))
        takes = {n: Take.load(Clip.load(clip), Masks.load(masks), None, moments) for n, clip, masks in given}
    for judge, prompt in enumerate(answers.deal(sheets, key, args.folder, takes), 1):
        print(f"===== judge {judge} =====\n{prompt}")


def _collect(args: argparse.Namespace) -> None:
    judges = [text.partition("=") for text in args.transcripts]
    report = answers.collect(args.folder, [(int(judge), Path(path)) for judge, _, path in judges])
    print(report.save(args.answers), report.metrics)
    print("\n".join(note for note in report.notes if '"void"' in note))


def _read(args: argparse.Namespace) -> None:
    call(modules.read, _made(args) | {"answers": args.answers}, args.out)
    report = Report.load(args.out / "report")
    print("\n".join([*(f"{name:36} {value}" for name, value in report.metrics.items()), *report.notes]))


def _parent(args: argparse.Namespace) -> None:
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        report = parent.gather(args.pairs, Path(scratch) / "pictures")
        print(report.save(args.out), report.metrics)


def _viewer(args: argparse.Namespace) -> None:
    pairs = [Pair(**json.loads(line)) for line in Report.load(args.key).notes]
    print(viewer.verdict(pairs, args.letters))


if __name__ == "__main__":
    main()
