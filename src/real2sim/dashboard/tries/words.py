"""Sentences for the person at the page, in both languages."""

from __future__ import annotations

from collections.abc import Mapping

from .. import Trouble

Say = dict[str, str]
SOUNDS = {"l", "m", "n", "r", "1", "3", "6", "7", "8", "0"}  # what ends a word that is read with a consonant at its end


def particle(word: str, after_consonant: str, after_vowel: str) -> str:
    """The Korean particle that fits the last sound of the word before it."""
    last = word.rstrip()[-1:].lower()
    closed = (ord(last) - 0xAC00) % 28 > 0 if "가" <= last <= "힣" else last in SOUNDS
    return after_consonant if closed else after_vowel


def with_particle(word: str, after_consonant: str, after_vowel: str) -> str:
    return word + particle(word, after_consonant, after_vowel)


def capital(sentence: str) -> str:
    return sentence[:1].upper() + sentence[1:]


def impossible(code: str, en: str, ko: str) -> Trouble:
    """A change that cannot be computed, and why."""
    return Trouble(422, code, en, ko)


def out_of_range(what: Say, low: float, high: float, unit: str = "") -> Trouble:
    unit = f" {unit}" if unit else ""
    if high == float("inf"):
        en, ko = f"{low:g}{unit} or more", f"{low:g}{unit} 이상이어야 합니다"
    else:
        en, ko = f"from {low:g} to {high:g}{unit}", f"{low:g}에서 {high:g}{unit} 사이여야 합니다"
    return impossible(
        "out_of_range", f"{capital(what['en'])} has to be {en}.", f"{with_particle(what['ko'], '은', '는')} {ko}."
    )


def named(names: Mapping[str, Say], thing: str) -> Say:
    return names.get(thing) or {"en": thing, "ko": thing}
