"""Korean particles fit the last sound of the word before them; web/words/fill.js follows the same rule."""

from __future__ import annotations

import pytest

from real2sim.dashboard.tries.words import out_of_range, with_particle


@pytest.mark.parametrize(
    ("word", "joined"),
    [
        ("파란색 블록", "파란색 블록을"), ("막대", "막대를"), ("공", "공을"), ("추", "추를"), ("ball", "ball을"), ("disc", "disc를"),
        ("0.16", "0.16을"), ("0.12", "0.12를"), ("10", "10을"), ("20 g", "20 g을"), ("1.5 kg", "1.5 kg을"),
        ("32 mm", "32 mm를"), ("4 cm", "4 cm를"), ("2 m", "2 m를"),
    ],
)  # fmt: skip
def test_the_particle_fits_the_sound(word: str, joined: str) -> None:
    assert with_particle(word, "을", "를") == joined


def test_a_range_reads_well_in_both_languages() -> None:
    said = out_of_range({"en": "the weight", "ko": "무게"}, 0.001, 1000, "kg").say
    assert said == {
        "en": "The weight has to be from 0.001 to 1000 kg.",
        "ko": "무게는 0.001에서 1000 kg 사이여야 합니다.",
    }
    assert out_of_range({"en": "friction", "ko": "마찰"}, 0, float("inf")).say["ko"] == "마찰은 0 이상이어야 합니다."
