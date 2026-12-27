import json
from pathlib import Path

import pytest

from real2sim.judge.answers import collect, pictures, prompt

NAMES = ("bcdfg", "hjkmn", "pqrst")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for judge in ("01", "02"):
        (tmp_path / "x" / judge).mkdir(parents=True)
        for name in NAMES:
            (tmp_path / "x" / judge / f"{name}.png").touch()
    return tmp_path / "x"


def transcript(path: Path, calls: list[tuple[str, dict]], said: str) -> Path:
    """One line per entry, as the harness writes them: a turn may be spread over several lines, and lines may repeat."""
    lines = [
        {"type": "user", "message": {"role": "user", "content": "You are a blind judge ... bcdfg | left | 3 | no"}}
    ]
    for i, (tool, given) in enumerate(calls):
        block = {"type": "tool_use", "id": f"call{i}", "name": tool, "input": given}
        lines += [{"type": "assistant", "message": {"content": [block]}}] * 2
        lines.append({"type": "user", "message": {"content": [{"type": "tool_result", "content": "a picture"}]}})
    lines.append({"type": "assistant", "message": {"content": [{"type": "text", "text": said}]}})
    path.write_text("\n".join(map(json.dumps, lines)))
    return path


def reads(folder: Path, judge: int = 1) -> list[tuple[str, dict]]:
    return [("Read", {"file_path": str(file)}) for file in pictures(folder, judge)]


SAID = """bcdfg.png | left | 2 | Pale | flat blocks, no paint
`hjkmn` | **Right** | confidence 3 | ghost on the table
pqrst | right | 1 (guess) | the stick"""


def test_answers_come_from_the_transcript(folder: Path, tmp_path: Path) -> None:
    report = collect(folder, [(1, transcript(tmp_path / "a", reads(folder) + reads(folder)[:1], SAID))])
    assert report.metrics == {"judges": 1, "void": 0, "pictures_opened": 4}
    assert [json.loads(line) for line in report.notes] == [
        {"judge": 1, "name": "bcdfg", "side": "left", "confidence": 2, "reason": "Pale | flat blocks, no paint"},
        {"judge": 1, "name": "hjkmn", "side": "right", "confidence": 3, "reason": "ghost on the table"},
        {"judge": 1, "name": "pqrst", "side": "right", "confidence": 1, "reason": "the stick"},
    ]


def void(folder: Path, path: Path, calls: list[tuple[str, dict]], said: str = SAID) -> str:
    report = collect(folder, [(1, transcript(path, calls, said))])
    assert report.metrics["void"] == 1 and len(report.notes) == 1
    return json.loads(report.notes[0])["void"]


def test_a_judge_who_did_anything_else_does_not_count(folder: Path, tmp_path: Path) -> None:
    path, own = tmp_path / "a", reads(folder)
    assert "Bash" in void(folder, path, [*own, ("Bash", {"command": "ls"})])
    assert "key.json" in void(folder, path, [*own, ("Read", {"file_path": str(folder / "key.json")})])
    assert "/02/" in void(folder, path, [*own, *reads(folder, 2)[:1]])
    assert void(folder, path, own[:2]) == "did not open 1 of the pictures"
    assert void(folder, path, own, SAID.rpartition("\n")[0]) == "answered 2 pairs instead of the 3 shown"


def test_a_replacement_stands_beside_the_void_judge(folder: Path, tmp_path: Path) -> None:
    bad = transcript(tmp_path / "bad", [("Bash", {"command": "ls"})], SAID)
    good = transcript(tmp_path / "good", reads(folder), SAID)
    report = collect(folder, [(1, bad), (1, good)])
    assert report.metrics["judges"] == 1 and report.metrics["void"] == 1 and len(report.notes) == 4


def test_the_prompt_names_the_files_and_nothing_about_us(folder: Path) -> None:
    text = prompt(pictures(folder, 1))
    assert all(str(file) in text for file in pictures(folder, 1)) and "these 3 image files" in text
    assert not any(word in text.lower() for word in ("real2sim", "domino", "take", "damage", "control"))
