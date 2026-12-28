"""What came of a try, in a sentence or two: what happens otherwise than in the scene as it was. The whole table of what happens when stands below
it on the page, so only what somebody would tell a friend is said here, the most striking first."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from .words import Say, named, with_particle

MOST = 2  # sentences
SEEN = 0.1  # of a time since the start: nobody misses a smaller difference
FAR, SHARE = 5e-3, 0.1  # m, and of the length itself

_Told = Callable[[Any, Any], Iterator[Say]]


def tells(facts: Sequence[Mapping[str, Any]], names: Mapping[str, Say], free: int) -> list[Say]:
    """`facts` as `happens.facts` gives them; `free`: how many things nobody holds. Empty: the same happens as before."""
    kinds: list[tuple[str, _Told]] = [
        ("fall", lambda now, was: _falls(now, was, free)),
        ("rests", _rests),
        ("travels", _length("gets {now} far instead of {was}", "{was} 대신 {now} 갑니다")),
        ("bounces", _length("bounces {now} high instead of {was}", "{was} 대신 {now} 튀어 오릅니다")),
        ("height", _length("ends {now} above the table instead of {was}", "{was} 대신 {now} 높이에서 멈춥니다")),
        ("on_top", _on_top),
    ]
    found: list[Say] = []
    for kind, told in kinds:
        for fact in facts:
            name, _, thing = fact["id"].partition(":")
            if name != kind or fact["value"] == fact["original"]:
                continue
            for said in told(fact["value"], fact["original"]):
                found.append(_about(said, names, thing) if kind in ("travels", "bounces", "height") else said)
    return found[:MOST]


def _falls(now: int, was: int, free: int) -> Iterator[Say]:
    if now == 0:
        yield {"en": "Nothing falls over.", "ko": "아무것도 쓰러지지 않습니다."}
    elif now >= free:
        yield {"en": f"All {now} fall over.", "ko": f"{now}개가 모두 쓰러집니다."}
    else:
        falls, only = "falls" if now == 1 else "fall", "만" if now < was else "가"
        yield {"en": f"{now} of {free} {falls} over.", "ko": f"{free}개 가운데 {now}개{only} 쓰러집니다."}


def _rests(now: float | None, was: float | None) -> Iterator[Say]:
    if now is None:
        yield {"en": "Not everything comes to rest by the end.", "ko": "끝날 때까지 다 멈추지는 않습니다."}
    elif was is None:
        yield {"en": "Everything comes to rest.", "ko": "모두 멈춥니다."}
    elif abs(now - was) > SEEN * max(now, was):
        by, en, ko = abs(now - was), *(("earlier", "일찍") if now < was else ("later", "늦게"))
        yield {"en": f"Everything comes to rest {by:.1f} s {en}.", "ko": f"{by:.1f}초 {ko} 모두 멈춥니다."}


def _on_top(now: int, was: int) -> Iterator[Say]:
    if now == 0:
        yield {"en": "Nothing ends on top of another.", "ko": "다른 물건 위에 놓이는 것이 없습니다."}
    else:
        en = f"{now} {'ends' if now == 1 else 'end'} on top of another, not {was}."
        yield {"en": en, "ko": f"다른 물건 위에 놓이는 것이 {was}개가 아니라 {now}개입니다."}


def _length(en: str, ko: str) -> _Told:
    def told(now: float | None, was: float | None) -> Iterator[Say]:
        if now is not None and was is not None and abs(now - was) > max(FAR, SHARE * max(now, was)):
            values = {"now": _metres(now), "was": _metres(was)}
            yield {"en": f"{en.format(**values)}.", "ko": f"{ko.format(**values)}."}

    return told


def _about(said: Say, names: Mapping[str, Say], thing: str) -> Say:
    if not thing:
        return {"en": f"It {said['en']}", "ko": said["ko"]}
    en, ko = named(names, thing).values()
    return {"en": f"The {en} {said['en']}", "ko": f"{with_particle(ko, '이', '가')} {said['ko']}"}


def _metres(value: float) -> str:
    """As the page writes a length."""
    unit, factor = next(((u, f) for u, f in (("m", 1.0), ("cm", 1e-2)) if abs(value) >= f * 0.9995), ("mm", 1e-3))
    return f"{float(f'{value / factor:.3g}'):g} {unit}"
