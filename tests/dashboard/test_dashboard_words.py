"""Every word of the page in both languages: none missing, none unused, none said twice, and Korean as one writes it."""

from __future__ import annotations

import re
import tomllib
from collections import defaultdict
from pathlib import Path

import pytest

from real2sim import dashboard

HOME = Path(dashboard.__file__).parent
WEB = HOME / "web"
SCRIPTS = sorted(path for path in WEB.rglob("*.js") if path.parent.name != "words" and path.name != "gallery.js")
HANGUL = re.compile(r"[가-힣]")
FITS = {"을", "이", "은", "과", "으로"}  # what `{thing:을}` may ask for, as in words/fill.js
WRONG_KOREAN = {  # how it looks -> what to write
    r"십시오": "-세요",
    r"드립니다|드릴게요|드려요": "보여 줍니다",
    r"(해|돼|봐|줘|있어|없어|이에|예|네|군|죠)요[.?!]?$": "합니다체",
    r"(?<![니])다\.": "합니다체",
    r"\((으|이|은|는|을|를|와|과)\)|[을를이가은는]/[을를이가은는]": "{name:을}, which finds the right one",
    r"\}(을|를|은|는|이|가|와|과|로|으로)(?![가-힣])": "{name:을}, which finds the right one",
    r"유저|디바이스|동영상|(?<!HDR )비디오(?! 녹화)|시뮬(?!레이션)|클릭": "사용자, 기기, 영상, 시뮬레이션, 누르기",
    r"물체|오브젝트|객체|휘는 물건": "물건, 부드러운 물건",
    r"(마찰계수|강성|반발계수).|.(마찰계수|강성|반발계수)": "미끄러움, 단단함, 튀는 정도; the proper name only stands alone, small beside them",
}


def _words(language: str) -> dict[str, str]:
    """`part.word` -> text. The file may only be written with one word on each line, so that two lanes never touch the same one."""
    made, part, wrong = {}, None, []
    body = (WEB / "words" / f"{language}.js").read_text().partition("export default {\n")[2]
    for line in body.removesuffix("};\n").splitlines():
        if opens := re.fullmatch(r"  (\w+): \{(\},)?", line):
            part = opens[1]
        elif word := re.fullmatch(r'    (\w+): "((?:[^"\\]|\\.)*)",', line):
            wrong += [f"twice: {part}.{word[1]}"] if f"{part}.{word[1]}" in made else []
            made[f"{part}.{word[1]}"] = word[2]
        elif line.strip() not in ("", "},") and not line.strip().startswith("//"):
            wrong.append(f"not one word on one line: {line.strip()[:80]}")
    assert not wrong, "\n".join(wrong)
    return made


EN, KO = _words("en"), _words("ko")
A_FILM = (
    r"(?i)\b(the|a|this|your|that|one|both|drawn|new|another|these|of|no|whole|in|two)\s+(\w+\s+)?films?\b|\bfilm’s\b"
)


def test_both_languages_have_the_same_words_in_the_same_order() -> None:
    assert not set(EN) ^ set(KO)
    assert list(EN) == list(KO)
    holes = {key: (_holes(EN[key]), _holes(KO[key])) for key in EN if _holes(EN[key]) != _holes(KO[key])}
    assert not holes, "what is filled in differs"


def _holes(text: str) -> set[str]:
    return set(re.findall(r"\{(\w+)(?::[^}]*)?\}", text))


def test_every_word_is_used_and_every_used_word_is_there() -> None:
    parts = "|".join(
        sorted({key.partition(".")[0] for key in EN} | {"home", "scene", "compare", "move", "lab", "make"})
    )
    used, made_up = set(), []
    for script in SCRIPTS:
        text = re.sub(r"^\s*(//|\*|/\*).*$", "", script.read_text(), flags=re.MULTILINE)
        used |= {".".join(key) for key in re.findall(rf"""["'`]({parts})\.(\w+)["'`]""", text)}
        made_up += [f"{script.name}: {call}" for call in re.findall(r"\bt\(`[^`]*\$\{[^)]*", text)]
    assert not made_up, "a key is written out, so that this test can find it"
    assert not used - set(EN), "used, and not in words/"
    assert not set(EN) - used, "in words/, and not used"


def test_one_thing_has_one_name() -> None:
    """The same sentence stands once, and the same word in one language is the same word in the other."""
    said = defaultdict(list)
    for key in EN:
        said[EN[key], KO[key]].append(key)
    assert not [keys for keys in said.values() if len(keys) > 1], "said twice: put it into `common`"
    for one, other in ((EN, KO), (KO, EN)):
        names = defaultdict(set)
        for key, text in one.items():
            names[text.lower()].add(other[key].lower())
        assert not {text: its for text, its in names.items() if len(its) > 1}


def _korean() -> list[tuple[str, str]]:
    """Every Korean sentence that somebody may see, also those of the server, with where it stands."""
    found = list(KO.items())
    for path in sorted(HOME.rglob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            found += [(f"{path.name}:{number}", text) for text in re.findall(r'"([^"]*[가-힣][^"]*)"', line)]
    for path in sorted(HOME.rglob("*.toml")):
        found += [
            (f"{path.name}: {where}", text)
            for where, text in _leaves(tomllib.loads(path.read_text()))
            if HANGUL.search(text)
        ]
    return found


def _english() -> list[tuple[str, str]]:
    """The same in English."""
    found = list(EN.items())
    for path in sorted(HOME.rglob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            shown = re.findall(r'"en": f?"([^"]*)"', line) + re.findall(r'Trouble\(\d+, "\w+", f?"([^"]*)"', line)
            found += [(f"{path.name}:{number}", text) for text in shown]
    for path in sorted(HOME.rglob("*.toml")):
        found += [
            (f"{path.name}: {where}", text)
            for where, text in _leaves(tomllib.loads(path.read_text()))
            if where.endswith("en")
        ]
    return found


def test_a_recording_is_a_video() -> None:
    """In what somebody reads; "film" is only what one does with a camera."""
    assert not [f"{where}: {text}" for where, text in _english() if re.search(A_FILM, text)]


def _leaves(value: object, where: str = "") -> list[tuple[str, str]]:
    if isinstance(value, dict):
        return [leaf for key, one in value.items() for leaf in _leaves(one, f"{where}.{key}".strip("."))]
    if isinstance(value, list):
        return [leaf for one in value for leaf in _leaves(one, where)]
    return [(where, value)] if isinstance(value, str) else []


def test_korean_is_written_as_one_writes_it() -> None:
    wrong = [
        f"{where}: {text}  ->  {better}"
        for where, text in _korean()
        for form, better in WRONG_KOREAN.items()
        if re.search(form, text)
    ]
    assert not wrong, "\n".join(wrong)
    assert not {key for key, text in KO.items() for hole in re.findall(r"\{\w+:([^}]*)\}", text) if hole not in FITS}


@pytest.mark.parametrize("language", [EN, KO], ids=["en", "ko"])
def test_marks_are_the_right_ones(language: dict[str, str]) -> None:
    """Quotes “…”, a real minus and ellipsis nowhere, no exclamation, no space before a stop."""
    wrong = {
        key: text for key, text in language.items() if re.search(r"\.\.\.|…|!|'| [.,?]|\\\"", text.replace("{", ""))
    }
    assert not wrong
