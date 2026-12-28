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
RIGID = {  # the areas of recipes/chains/rigid.toml and of what looks at a new film, and there the files that its steps use
    "intake": "*",
    "ingest": "*",
    "segment": "*",
    "register": "*",
    "track": "solve",
    "scene": "build driver start",
    "sysid": "priors fit distances motion",
    "engines/mujoco": "__init__ modules",
    "plate": "background grain modules",
    "light": "fit modules search solve",
    "render": "modules layers",
    "evaluate": "show video",
}
# What no answer of a person can change: the pipeline handed something on that does not fit, or a recipe was written by hand.
INSIDE = {
    "bad_credit", "bad_crop", "bad_frame", "bad_mass", "bad_model", "bad_strategy", "blew_up", "course_too_short",
    "driver_unknown", "frame_without_mask", "impossible_value", "lens_distortion", "masks_incomplete", "masks_missing",
    "mixed_scale",
    "no_driver_frames", "no_friction", "no_mask", "no_material", "no_places", "no_plate", "no_pose", "no_result",
    "no_second_setting", "no_shutter", "no_still_frames", "no_still_patch", "no_such_frames", "no_such_number",
    "no_such_thing", "no_textures", "not_measured", "not_metric", "nothing_to_hold", "other_camera", "other_clock",
    "other_engine", "other_grid", "other_mesh", "out_of_range", "rollout_too_short", "sizes_differ",
    "soft_thing_moves", "soft_things", "still_unknown", "unknown_colors", "unknown_parameter",
}  # fmt: skip


def refused(folder: str, files: str) -> Iterator[str]:
    """The codes that these files refuse with."""
    for name in files.split():
        for file in (SOURCE / folder).glob(f"{name}.py"):
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Refused":
                    words = (part.value for part in ast.walk(node.args[0]) if isinstance(part, ast.Constant))
                    yield from (word for word in words if re.fullmatch("[a-z_]+", word))


def test_every_refusal_has_words_or_is_named_as_one_from_inside() -> None:
    codes = {code for folder, files in RIGID.items() for code in refused(folder, files)}
    assert codes - set(says.REFUSED) == INSIDE
    assert not INSIDE & set(says.REFUSED)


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
