"""docs/credits.md follows the code: what its table names is there, and every paper the code gives a number of is on it."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
if not (ROOT / "docs").is_dir():
    pytest.skip("this copy has no docs, as on scripts/dev/test_remote.py", allow_module_level=True)
CODE = ROOT / "src" / "real2sim"
PAGE = (ROOT / "docs" / "credits.md").read_text(encoding="utf-8")
FIRST_CELLS = re.findall(r"(?m)^\| (`.*?) \|", PAGE)  # only rows about our own code begin with a name in backticks
PLACES = [place for cell in FIRST_CELLS for place in re.findall(r"`([\w/]+(?:/|\.py))`(?: \(([^)]*)\))?", cell)]
DEFINED = r"(?m)^\s*(?:def|class) {0}\b|^{0}\b.*=|\b{0}: \w"  # a function, a class, a constant, a parameter
PAPER = (
    r"(?i)arxiv(?:\.org/(?:abs|pdf)/|[ :]+)((?:[a-z-]+/)?\d{4}\.?\d{3,5})|\b(10\.\d{4,9}/[^\s\"'`<>]*[^\s\"'`<>.,;:)])"
)


@pytest.mark.parametrize(("path", "names"), PLACES)
def test_the_page_names_what_exists(path: str, names: str) -> None:
    assert (CODE / path).exists(), f"{path} is gone: change or remove its line in docs/credits.md"
    for name in re.findall(r"`(\w+)`", names):
        assert re.search(DEFINED.format(name), (CODE / path).read_text(encoding="utf-8")), f"{path} has no {name}"


def test_papers_named_in_the_code_are_credited() -> None:
    named = {(a or b, f.name) for f in CODE.rglob("*.py") for a, b in re.findall(PAPER, f.read_text(encoding="utf-8"))}
    assert named, "the search finds nothing any more"
    assert not [(paper, file) for paper, file in sorted(named) if paper not in PAGE], "add them to docs/credits.md"
