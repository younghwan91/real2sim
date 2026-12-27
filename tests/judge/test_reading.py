import dataclasses
import json
from collections.abc import Callable

import pytest

from real2sim.contract import Refused, Report
from real2sim.judge.protocol import CROPS, LEVELS, SIGHT, WINDOWS, Pair, deal, seal
from real2sim.judge.reading import read, topic

OTHER = {"left": "right", "right": "left"}


def answered(
    right: Callable[[Pair, int], bool],
    rendered: tuple[int, ...] = (1,),
    reason: str = "pale",
    parents: tuple[str, ...] = (),
) -> tuple[Report, Report, Report]:
    """`right(pair, n)`: whether the judge names the side in the key, for the n-th pair of its kind."""
    pairs = deal(rendered, WINDOWS, CROPS, SIGHT, 3, parents)
    lines, count = [], dict.fromkeys(("test", "sight", "real", "parent", "matched"), 0)
    for pair in pairs:
        side = pair.side if right(pair, count[pair.kind]) else OTHER[pair.side]
        count[pair.kind] += 1
        lines.append({"judge": pair.judge, "name": pair.name, "side": side, "confidence": 2, "reason": reason})
    key = Report(notes=[json.dumps(dataclasses.asdict(pair)) for pair in pairs])
    design = json.dumps({"windows": WINDOWS, "crops": CROPS, "levels": LEVELS})
    return Report(notes=[f"key sha256 {seal(key.notes)}", design]), key, Report(notes=[*map(json.dumps, lines)])


def score(tests: int, sights: int = 20, rendered: tuple[int, ...] = (1,)) -> Report:
    return read(*answered(lambda pair, n: n < {"test": tests, "sight": sights, "real": 5}[pair.kind], rendered))


def test_the_limits_fail_a_build_on_both_ends_and_never_pass_one() -> None:
    for rendered, low, high in (((1,), 4, 16), ((1, 2), 12, 28)):
        for count in (high, low):
            report = score(count, rendered=rendered)
            assert "FAIL" in " ".join(report.notes) and len(report.gates) == 1 and not report.check()
        for count in (high - 1, low + 1):
            report = score(count, rendered=rendered)
            assert "found nothing" in " ".join(report.notes) and not report.gates and not report.passed


def test_judges_who_miss_the_damage_can_fail_a_build_and_nothing_else() -> None:
    for tests in (15, 10, 4, 0):
        blind = score(tests, sights=16)
        assert "test/right" not in blind.metrics and "nothing is read" in " ".join(blind.notes) and not blind.gates
        assert not any("gave ours away" in note for note in blind.notes)
        assert score(tests, sights=17).metrics["test/right"] == tests
    for sights in (0, 16, 17):
        report = score(16, sights=sights)
        assert len(report.gates) == 1 and any("FAIL" in note for note in report.notes)
        assert any(f"caught {sights} of 20 damaged pictures" in note for note in report.notes)


def test_counts_add_up_by_take_window_and_crop() -> None:
    report = read(*answered(lambda pair, n: pair.kind != "test" or pair.window != "rest", (1, 2)))
    counts = report.metrics
    assert (
        counts["test/right"] == 30 and counts["test/window/rest/right"] == 0 and counts["test/window/rest/pairs"] == 10
    )
    for field in ("take", "window", "crop"):
        names = {name for name in counts if name.startswith(f"test/{field}/")}
        assert sum(counts[name] for name in names if name.endswith("/right")) == 30
        assert sum(counts[name] for name in names if name.endswith("/pairs")) == 40


def test_every_damage_is_reported_with_its_size_and_a_screen_says_what_it_means() -> None:
    for report in (score(10), score(20), score(10, sights=3)):
        text = "\n".join(report.notes)
        for words in (
            "3 times their fine detail",
            "1.2 times as strong",
            "1.2 px soft",
            "100% of the shadow",
            "3 px above",
        ):
            assert text.count(words) == 1
    assert "smoothed, blocks without texture and 1.2 px soft: 4 of 4" in "\n".join(score(10).notes)
    nothing = next(note for note in score(10).notes if "found nothing" in note)
    assert "judges who catch these damages did not find ours" in nothing and "nothing about smaller faults" in nothing


def test_reasons_are_ranked_and_what_was_said_of_real_pictures_stands_apart() -> None:
    sheets, key, answers = answered(lambda pair, n: pair.kind != "test" or n < 17)
    pairs = {pair.name: pair for pair in (Pair(**json.loads(line)) for line in key.notes)}
    lines = [json.loads(line) for line in answers.notes]
    tests = [line for line in lines if pairs[line["name"]].kind == "test"]
    for n, line in enumerate(tests):
        line["reason"] = "no shadow under the red block" if n < 10 else "wood stick too clean" if n < 17 else "blurred"
    for line in lines:
        if pairs[line["name"]].kind == "real":
            line["reason"] = "stands perfectly upright"
    notes = read(sheets, key, Report(notes=list(map(json.dumps, lines)))).notes
    ours, real = (
        next(n for n, note in enumerate(notes) if words in note) for words in ("gave ours away", "real pictures")
    )
    ranked = {
        where: [note for note in its if note[0].isdigit()]
        for where, its in (("ours", notes[ours:real]), ("real", notes[real:]))
    }
    assert [line.split(":")[0] for line in ranked["ours"]] == ["1. shadows and contact", "2. stick and tape"]
    assert [line.split(":")[0] for line in ranked["real"]] == ["1. places and motion", "2. blur"]
    assert "10 of 17" in ranked["ours"][0] and "10 of 13" in ranked["real"][0] and "3 of 13" in ranked["real"][1]
    stood = next(pair for pair in pairs.values() if pair.kind == "real")  # the judge named the side of take 2
    assert any(
        f"[take 2, frames {'/'.join(map(str, WINDOWS[stood.window]))}, {stood.crop}]" in note for note in notes[real:]
    )


@pytest.mark.parametrize(("tests", "sights"), [(10, 14), (10, 18), (16, 14)])  # no verdict, nothing found, failed
def test_what_was_said_beside_a_damaged_copy_is_no_remark_about_a_real_picture(tests: int, sights: int) -> None:
    limit = {"test": tests, "sight": sights, "real": 5}
    sheets, key, answers = answered(lambda pair, n: n < limit[pair.kind])
    damage = {pair.name: pair.damage for pair in (Pair(**json.loads(line)) for line in key.notes)}
    lines = [json.loads(line) for line in answers.notes]
    missed = [line for line in lines if damage[line["name"]]][sights:]
    for line in missed:
        line["reason"] = f"softer than the other side, {line['name']}"
    notes = read(sheets, key, Report(notes=list(map(json.dumps, lines)))).notes
    real, beside = (
        next(n for n, note in enumerate(notes) if words in note) for words in ("Said of real", "damaged copy")
    )
    assert real < beside and f"blur: {len(missed)} of {len(missed)}," in notes[beside + 1]
    for line in missed:
        said = [n for n, note in enumerate(notes) if line["name"] in note]
        assert len(said) == 1 and said[0] > beside and notes[said[0]].endswith(f", beside {damage[line['name']]}]")


def test_a_changed_key_or_a_missing_judge_is_refused() -> None:
    sheets, key, answers = answered(lambda pair, n: True)
    first = json.loads(key.notes[0])
    changed = json.dumps(first | {"side": OTHER[first["side"]]})
    with pytest.raises(Refused, match="broken_seal"):
        read(sheets, Report(notes=[changed, *key.notes[1:]]), answers)
    others = [line for line in answers.notes if json.loads(line)["judge"] != 4]
    gone = [json.dumps({"judge": 4, "void": "did something else: Bash ls"})]
    with pytest.raises(Refused, match="judge 4"):
        read(sheets, key, Report(notes=others + gone))


def test_the_report_claims_nothing_that_one_event_cannot_show() -> None:
    for report in (score(20), score(10), score(0), score(20, sights=3)):
        text = " ".join(report.notes).lower()
        assert not any(word in text for word in ("chance", "indistinguishable", "passes", "p-value"))


@pytest.mark.parametrize(
    ("reason", "about"),
    [
        ("Contact shadows washed out around the blocks", "shadows and contact"),
        ("Table shows a faint rectangular ghost", "leftovers in the background"),
        ("Blocks are paler than painted wood", "colours"),
        ("Yellow face lacks paint bumps", "surface texture"),
        ("Purple block leans on blue instead of lying flat", "places and motion"),
        ("Tape on the turntable looks different", "stick and tape"),
        ("It just looks odd", "other"),
    ],
)
def test_topics(reason: str, about: str) -> None:
    assert topic(reason) == about


def compared(test: int, matched: int, parent: int, sight: int = 20) -> str:
    """The line on the comparison when the simulation was named so often in 20, 10 and 10 pairs."""
    limit = {"test": test, "matched": matched, "parent": parent, "sight": sight, "real": 5}
    names = tuple(f"scene-{n}" for n in range(10))
    report = read(*answered(lambda pair, n: n < limit[pair.kind], parents=names))
    counts = report.metrics
    assert (counts["parent/right"], counts["matched/right"], counts["test/right"]) == (parent, matched, test)
    assert sum(counts[f"parent/crop/{name}/right"] for name in names) == parent
    assert any(f"named in {parent} of 10 pairs from the parent's page" in note for note in report.notes)
    return next(note for note in report.notes if "Weak evidence" in note)


def test_ours_beat_the_parents_only_when_both_ways_of_showing_them_say_so() -> None:
    assert "named ours less often than theirs" in compared(test=11, matched=5, parent=6)
    for test, matched, parent in ((12, 5, 6), (11, 6, 6), (0, 0, 0)):
        assert "we lost this one" in compared(test, matched, parent)


def test_judges_who_miss_the_control_can_say_that_we_lost_but_not_that_we_won() -> None:
    assert "decides nothing" in compared(test=17, matched=8, parent=9, sight=16)
    assert "we lost this one" in compared(test=17, matched=9, parent=9, sight=16)


def test_the_comparison_never_moves_the_verdict_on_the_build() -> None:
    names = tuple(f"scene-{n}" for n in range(10))
    alone = read(*answered(lambda pair, n: pair.kind != "test" or n < 16))
    beside = read(*answered(lambda pair, n: pair.kind != "test" or n < 16, parents=names))
    assert alone.gates == beside.gates and len(alone.gates) == 1
