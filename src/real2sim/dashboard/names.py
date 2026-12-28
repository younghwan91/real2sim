"""What things are called, in both languages."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

Say = dict[str, str]

_WORDS = {en: ko for table in tomllib.loads(Path(__file__).with_name("names.toml").read_text()).values() for en, ko in table.items()}
_ENDS = re.compile(r"[,(:;]| (?:with|held|that|which|on|in|of) ")  # where a name ends and what is said about the thing begins


def label(text: str) -> Say:
    """What a recipe calls a thing. In Korean when every word of the name is known; a name that is Korean already is that in both."""
    en = _ENDS.split(text.replace("_", " ").strip(), maxsplit=1)[0].strip()
    ko = [_WORDS.get(word.lower()) for word in en.split()]
    return {"en": en, "ko": " ".join(ko) if ko and all(ko) else en}


def surface(name: str) -> Say:
    """What touches: by its name in `Asset.surface`; `support` is what everything stands on."""
    return label("table" if name == "support" else name)
