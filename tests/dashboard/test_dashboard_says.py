"""Every step of a run and every refusal has words in both languages."""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

import real2sim
from real2sim.core import PROJECT
from real2sim.dashboard.drafts import says

SOURCE = Path(real2sim.__file__).parent
RECIPES = PROJECT / "recipes"
# The areas that look at the film, or at what somebody has said about it, and the files there that the steps of recipes/chains/rigid.toml use.
LOOKS = {
    "intake": "*",
    "ingest": "*",
    "segment": "*",
    "register": "*",
    "track": "solve",
    "scene": "build driver start",
    "sysid": "priors fit distances motion",
    "plate": "background grain modules",
    "light": "fit modules search solve",
    "things": "*",  # recipes/chains/things.toml
}
# What comes after them. When it refuses, something was handed on that does not fit, so none of its refusals has to be named here.
LATER = {"engines/mujoco": "__init__ modules", "render": "modules layers", "evaluate": "show video"}
# What no answer of a person can change: the pipeline handed something on that does not fit, or a recipe was written by hand.
INSIDE = {
    "bad_mass", "bad_model", "bad_strategy", "blew_up", "frame_without_mask", "masks_incomplete", "masks_missing", "mixed_scale",
    "no_driver_frames", "no_mask", "no_places", "no_plate", "no_pose", "no_second_setting", "no_shutter", "no_still_frames",
    "no_still_patch", "no_such_frames", "no_such_number", "no_such_thing", "not_measured", "not_metric", "nothing_to_hold",
    "other_camera", "out_of_range", "sizes_differ", "soft_thing_moves", "soft_things", "still_unknown", "unknown_colors",
}  # fmt: skip
OURS = {"look_broke", "things_hand"}  # of the first look at a video, see drafts
# Of the chain for any things, whose words are here before it is.
AWAITED = {
    "things_no_start", "things_too_few_frames", "on_a_slope", "no_kind", "outline_off", "no_scale", "nothing_there", "never_at_rest",
    "comes_in_later", "things_driver_not_steady", "over_the_edge",
}  # fmt: skip


def refused(areas: dict[str, str]) -> Iterator[str]:
    """The codes that these files refuse with."""
    for folder, files in areas.items():
        for file in (file for name in files.split() for file in (SOURCE / folder).glob(f"{name}.py")):
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("Refused", "refused"):
                    words = (part.value for part in ast.walk(node.args[0]) if isinstance(part, ast.Constant))
                    yield from (word for word in words if re.fullmatch("[a-z_]+", word))


def test_every_refusal_of_what_looks_at_a_film_has_words_or_is_named_as_one_from_inside() -> None:
    assert set(refused(LOOKS)) - set(says.REFUSED) - {"no_model", "bad_size"} == INSIDE  # the two are of `things`


def test_there_are_no_words_for_a_refusal_that_is_gone() -> None:
    codes = {
        word
        for area, files in (LOOKS | LATER).items()
        for code in refused({area: files})
        for word in (code, f"{area}_{code}")
    }
    assert set(says.REFUSED) - OURS - AWAITED <= codes


def test_a_code_can_say_something_else_in_another_area() -> None:
    assert says.refusal("no_start", "")["ask"] == "size" and says.refusal("no_start", "", "things")["ask"] == "video"
    assert says.refusal("no_lock", "", "things") == says.refusal("no_lock", "")


@pytest.mark.parametrize("recipe", ["chains/rigid", "chains/soft", "offline"])
def test_every_step_has_a_name(recipe: str) -> None:
    """Of what somebody can make here; no crash is among it."""
    used = {
        step["use"]
        for step in tomllib.loads((RECIPES / f"{recipe}.toml").read_text())["steps"].values()
        if step.get("use")
    }
    assert used <= set(says.STEPS)


def test_a_step_that_nobody_has_named_still_has_one() -> None:
    assert says.step("dance.slow_waltz") == {"en": "dance slow waltz", "ko": "dance slow waltz"}


def test_every_refusal_leads_back_to_an_answer() -> None:
    assert {its["ask"] for table in (says.REFUSED, says.TAKES) for its in table.values()} <= set(says.QUESTIONS)


def test_a_refusal_from_inside_keeps_its_own_words_beside_ours() -> None:
    said = says.refusal("no_pose", "nobody measured where red is")
    assert said["say"]["en"].startswith("This step could not") and said["detail"] == "nobody measured where red is"
    assert says.refusal("no_lock", "")["ask"] == "size"


def test_both_languages_say_something_short_and_plain() -> None:
    for table in (says.STEPS, says.REFUSED, says.ENDED, says.TAKES):
        for name, its in table.items():
            korean = [text for key, text in its.items() if key.endswith("ko")]
            english = [text for key, text in its.items() if key.endswith("en")]
            assert len(korean) == len(english) >= 2, name
            assert all(re.search("[가-힣]", text) and len(text) < 90 for text in korean), name
            assert all(text.isascii() and len(text) < 160 for text in english), name
            assert its["now_ko" if "now_ko" in its else "next_ko"].endswith(("다.", "요.")), name
            assert not re.search(r"마찰|마스크|포즈|렌더|피팅|레시피|십시오", " ".join(korean)), name
