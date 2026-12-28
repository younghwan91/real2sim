"""One file holds every colour, size, weight, radius and space of the page, and what is written in them can be read."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from real2sim import dashboard

WEB = Path(dashboard.__file__).with_name("web")
TOKENS = WEB / "css" / "tokens.css"
SHEETS = sorted(path for path in WEB.rglob("*.css") if path != TOKENS)
SCRIPTS = sorted(WEB.rglob("*.js"))
RAW = {  # what only tokens.css may say -> how it looks
    "a colour": r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|oklch|oklab|color-mix|light-dark)\(|\b(?:white|black|gr[ae]y|red|green|blue|yellow|orange)\b",
    "a size": r"(?<![\w.-])\d*\.?\d+(?:px|rem|em|pt|cm|mm)\b",
    "a time": r"(?<![\w.-])\d*\.?\d+m?s\b",
}
CONDITIONS = {
    "(width < 900px)",
    "(width >= 900px)",
    "(hover: hover)",
    "(pointer: coarse)",
    "(prefers-reduced-motion: reduce)",
}
GROUNDS = ("--sunken", "--page", "--card", "--layer", "--accent-soft", "--bad-soft", "--warn-soft")
INKS = ("--ink", "--ink-quiet", "--accent", "--bad", "--warn")


def _said(sheet: Path) -> str:
    """The file without its comments, at the same lines."""
    return re.sub(r"/\*.*?\*/", lambda comment: "\n" * comment.group().count("\n"), sheet.read_text(), flags=re.DOTALL)


def _declarations(css: str) -> list[tuple[int, str, str]]:
    """Line, property and value of everything that a sheet sets."""
    found = re.finditer(r"(?:^|[;{])\s*([\w-]+)\s*:\s*([^;{}]+)(?=[;}])", css, flags=re.MULTILINE)
    return [(css.count("\n", 0, one.start(1)) + 1, one[1], " ".join(one[2].split())) for one in found]


def _tokens() -> dict[str, tuple[str, str]]:
    """The colours by name, for the light theme and for the dark one."""
    made = {}
    for _, name, value in _declarations(_said(TOKENS)):
        pair = re.fullmatch(r"light-dark\((#\w+), (#\w+)\)", value)
        if pair or re.fullmatch(r"#\w+", value):
            made[name] = pair.groups() if pair else (value, value)
    return made


@pytest.mark.parametrize("sheet", SHEETS, ids=lambda path: path.name)
def test_a_sheet_has_no_values_of_its_own(sheet: Path) -> None:
    wrong = []
    for line, name, value in _declarations(_said(sheet)):
        wrong += [f"{line}: {what} in {name}: {value}" for what, form in RAW.items() if re.search(form, value)]
        if name == "font-weight" and "var(" not in value and value != "inherit":
            wrong.append(f"{line}: a weight in {name}: {value}")
        if name.endswith("radius") and re.search(r"[1-9]", re.sub(r"var\([^)]*\)", "", value)):
            wrong.append(f"{line}: a radius in {name}: {value}")
    wrong += [
        f"@media {asked}" for asked in re.findall(r"@media\s+([^{]+?)\s*\{", _said(sheet)) if asked not in CONDITIONS
    ]
    assert not wrong, "\n".join([sheet.name, *wrong])


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_a_script_has_no_colours_and_widths_of_its_own(script: Path) -> None:
    wrong = [
        f"{number}: {line.strip()[:100]}"
        for number, line in enumerate(script.read_text().splitlines(), 1)
        if re.search(r"""["'`(\s]#[0-9a-fA-F]{3,8}["'`)\s;]|\brgba?\(""", line)
        or any(
            "width" in asked and asked not in CONDITIONS
            for asked in re.findall(r"""matchMedia\(["'](.+?)["']\)""", line)
        )
    ]
    assert not wrong, "\n".join([script.name, *wrong])


@pytest.mark.parametrize("sheet", [path for path in SHEETS if path.parent.name == "views"], ids=lambda path: path.name)
def test_a_view_dresses_only_its_own_things(sheet: Path) -> None:
    """So that no view changes how another one looks. What it wants of a shared part it says from a name of its own: `.home-card > .icon`."""
    heads = re.findall(r"(?:^|\})\s*([^@{}/]+?)\s*\{", _said(sheet))
    foreign = [
        one
        for head in heads
        for one in re.split(r",\s*(?![^(]*\))", head)
        if not re.match(rf"\.{sheet.stem}\b", one.strip())
    ]
    assert not foreign, f"{sheet.name}: {foreign}"


def test_every_token_is_there_and_is_used() -> None:
    everything = "\n".join(
        _said(path) if path.suffix == ".css" else path.read_text() for path in [TOKENS, *SHEETS, *SCRIPTS]
    )
    made = {name for _, name, _ in _declarations(_said(TOKENS)) if name.startswith("--")}
    here = set(re.findall(r"(--[\w-]+)\s*[:\"'`]", everything))  # what a sheet or a script sets by itself, such as --at
    used = set(re.findall(r"var\((--[\w-]+)", everything)) | set(re.findall(r"token\(\"(--[\w-]+)", everything))
    assert not used - here, f"used and nowhere set: {sorted(used - here)}"
    assert not made - used, f"set and nowhere used: {sorted(made - used)}"


def test_every_icon_is_used() -> None:
    drawn = re.findall(r'^  (\w+): "', (WEB / "ui" / "icon.js").read_text(), flags=re.MULTILINE)
    code = "\n".join(path.read_text() for path in SCRIPTS if path.name != "icon.js" and path.parent.name != "words")
    assert not [name for name in drawn if not re.search(rf"""["']{name}["']""", code)]


@pytest.mark.parametrize("theme", [0, 1], ids=["light", "dark"])
def test_every_ink_reads_on_every_ground(theme: int) -> None:
    its = {name: pair[theme] for name, pair in _tokens().items()}
    pairs = [(ink, ground) for ink in INKS for ground in GROUNDS] + [("--accent-ink", "--accent"), ("--page", "--ink")]
    pairs += [(ink, "--stage") for ink in ("--stage-ink", "--stage-ink-quiet", "--stage-accent")]
    faint = {
        f"{ink} on {ground}": contrast for ink, ground in pairs if (contrast := _contrast(its[ink], its[ground])) < 4.5
    }
    assert not faint
    assert _contrast(its["--stage-ink-quiet"], _over(its["--veil"], "#ffffff")) >= 4.5, "words on the brightest film"
    assert min(_contrast(its["--field"], its[ground]) for ground in ("--sunken", "--page", "--card", "--layer")) >= 3


def test_each_ground_is_lighter_than_the_one_below_it_in_the_dark() -> None:
    ladder = [_luminance(_tokens()[name][1]) for name in ("--stage", "--sunken", "--page", "--card", "--layer")]
    assert ladder == sorted(set(ladder))


def _channels(color: str) -> list[float]:
    return [int(color[at : at + 2], 16) / 255 for at in range(1, len(color), 2)]


def _over(veil: str, ground: str) -> str:
    *veiled, alpha = _channels(veil)
    return "#" + "".join(
        f"{round(255 * (a * alpha + b * (1 - alpha))):02x}" for a, b in zip(veiled, _channels(ground), strict=True)
    )


def _luminance(color: str) -> float:
    red, green, blue = (
        one / 12.92 if one <= 0.04045 else ((one + 0.055) / 1.055) ** 2.4 for one in _channels(color)[:3]
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast(one: str, other: str) -> float:
    lighter, darker = sorted((_luminance(one), _luminance(other)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)
