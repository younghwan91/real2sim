"""What things are called, in both languages: put together from the words of `names.toml`."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from .drafts import common

Say = dict[str, str]

_TABLE = tomllib.loads(Path(__file__).with_name("names.toml").read_text())
_WORDS = {en: ko for words in _TABLE.values() for en, ko in words.items()}
_NUMBERED = re.compile(r"[a-z]*\d+")  # such as d1, the same in every language
_ENDS = re.compile(r"[,(:;]| (?:with|held|that|which|on|in|of) ")  # what is said about a thing begins here


def thing(text: str, kind: str = "") -> Say:
    """What a recipe calls a thing. One that it only describes, as "purple", gets the name of its `kind`, "block"."""
    name = _ENDS.split(text.replace("_", " ").strip(), maxsplit=1)[0].strip()
    if kind in _TABLE["things"] and not set(name.lower().split()) & set(_TABLE["things"]):
        name = f"{name} {kind}"
    return _both(name)


def surface(name: str) -> Say:
    """What touches, by its name in `Asset.surface`; `support` is what everything stands on."""
    return _both("table" if name == "support" else name.replace("_", " "))


def is_thing(word: str) -> bool:
    """Whether a word names a thing by itself, as "block" does and "iron" does not."""
    return word in _TABLE["things"]


def _both(en: str) -> Say:
    """In Korean when every word is known, or its colour and the whole rest as a thing that `drafts` offers; as it is otherwise."""
    colour, _, rest = en.partition(" ")
    if colour in _TABLE["colours"] and (whole := common.named(rest)):
        return {"en": en, "ko": f"{_WORDS[colour]} {whole['name']['ko']}"}
    ko = [word if _NUMBERED.fullmatch(word) else _WORDS.get(word.lower()) for word in en.split()]
    return {"en": en, "ko": " ".join(ko) if ko and all(ko) else en}
