"""What things are called: every word of a recipe's name in Korean, or none."""

from __future__ import annotations

import pytest

from real2sim.dashboard import names


@pytest.mark.parametrize(
    "text, kind, en, ko",
    [
        ("purple wooden block", "block", "purple wooden block", "보라색 나무 블록"),
        (
            "pointed wooden stick, held by black tape on a turning black disc",
            "stick",
            "pointed wooden stick",
            "뾰족한 나무 막대",
        ),
        ("Red ball on the left", "", "Red ball", "빨간색 공"),
        ("kettlebell with a red print", "iron", "kettlebell", "케틀벨"),
        ("purple", "block", "purple block", "보라색 블록"),  # described only: it gets the name of what it is
        ("brown", "cotton", "brown", "갈색"),  # that is what it is made of, and no name
        ("d1", "domino", "d1 domino", "d1 도미노"),
        ("steaming teapot", "", "steaming teapot", "steaming teapot"),  # half in Korean would be worse than none
        ("printed plastic bracket", "bracket", "printed plastic bracket", "무늬 있는 플라스틱 받침대"),
        ("black pusher on a rod", "pusher", "black pusher", "검은색 밀대"),
        ("tennis ball", "ball", "tennis ball", "테니스 공"),
        ("파란 컵", "", "파란 컵", "파란 컵"),
        ("left_pillow", "", "left pillow", "왼쪽 베개"),
    ],
)
def test_a_thing(text: str, kind: str, en: str, ko: str) -> None:
    assert names.thing(text, kind) == {"en": en, "ko": ko}


def test_what_all_stand_on_is_the_table() -> None:
    assert names.surface("support") == {"en": "table", "ko": "탁자"}
    assert names.surface("cotton") == {"en": "cotton", "ko": "면"}
