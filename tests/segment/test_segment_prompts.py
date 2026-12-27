import cv2
import numpy as np
import pytest

from real2sim.contract import Refused
from real2sim.segment import prompts

BLOCKS = [
    {"id": name, "label": f"{name} wooden block", "role": "dynamic"}
    for name in ("purple", "blue", "green", "pink", "red", "yellow")
]
STICK = {"id": "stick", "label": "wooden stick on a black turntable", "role": "driver"}


@pytest.fixture(scope="module")
def scene(truth_domino):
    masks = truth_domino.load("masks")
    return truth_domino.load("clip").read(), {name: masks.mask(name) for name in masks.ids()}


def test_blocks_are_found_by_the_colour_in_their_label(scene):
    frames, truth = scene
    found = prompts.find(frames, BLOCKS)
    for name, (prompt,) in found.items():
        x0, y0, x1, y1 = (round(v) for v in prompt.box)
        rows, cols = np.nonzero(truth[name][prompt.frame])
        assert abs(np.array([x0, y0, x1, y1]) - [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]).max() <= 3, (
            name
        )
        ((x, y),) = prompt.points
        assert truth[name][prompt.frame][int(y), int(x)], name


def test_the_driver_is_what_moves_before_anything_else(scene):
    frames, truth = scene
    for prompt in prompts.find(frames, [*BLOCKS, STICK])["stick"]:
        stick = truth["stick"][prompt.frame]
        assert prompt.frame <= 9  # the first contact is at 0.3 s
        assert sum(stick[int(y), int(x)] for x, y in prompt.points) >= 3
        assert (prompt.changed & stick).sum() > 0.75 * stick.sum()


@pytest.mark.parametrize("kind", ["box", "point"])
def test_the_driver_is_found_as_well_when_the_other_prompts_are_written(scene, kind):
    frames, truth = scene
    found = prompts.find(frames, BLOCKS)
    where = {name: prompt.box if kind == "box" else prompt.points[0] for name, (prompt,) in found.items()}
    written = [block | {"prompt": {kind: where[block["id"]]}} for block in BLOCKS]
    for prompt in prompts.find(frames, [*written, STICK])["stick"]:
        stick = truth["stick"][prompt.frame]
        assert prompt.frame <= 9
        assert (prompt.changed & stick).sum() > 0.75 * stick.sum()


def test_a_camera_that_slides_by_half_a_pixel_is_no_motion_of_the_blocks(scene):
    frames, _ = scene
    size = frames.shape[2], frames.shape[1]
    slides = [np.float32([[1, 0, 0.5 * min(i / 4, 1)], [0, 1, 0]]) for i in range(len(frames))]
    slid = np.stack([cv2.warpAffine(f, m, size, borderMode=cv2.BORDER_REPLICATE) for f, m in zip(frames, slides)])
    still, moved = (max(p.frame for p in prompts.find(part, [*BLOCKS, STICK])["stick"]) for part in (frames, slid))
    assert moved >= still - 1


def test_a_clip_that_ends_at_the_first_contact_gives_the_same_prompts(scene):
    frames, truth = scene
    whole, cut = (prompts.find(part, [*BLOCKS, STICK]) for part in (frames, frames[:9]))
    for block in BLOCKS:
        assert whole[block["id"]] == cut[block["id"]]
    stick = truth["stick"][cut["stick"][0].frame]
    assert sum(stick[int(y), int(x)] for x, y in cut["stick"][0].points) >= 3


def test_a_prompt_in_the_recipe_wins(scene):
    frames, _ = scene
    given = BLOCKS[0] | {"prompt": {"frame": 4, "box": [10, 20, 30, 40]}}
    assert prompts.find(frames, [given])["purple"] == [prompts.Prompt(4, (10, 20, 30, 40))]
    given = STICK | {"prompt": {"point": [7.5, 9]}}
    assert prompts.find(frames, [given])["stick"] == [prompts.Prompt(0, None, ((7.5, 9),))]


@pytest.mark.parametrize(
    "prompt", [{"frame": 0}, {"box": [0, 0, 1, 1], "colour": "red"}, {"frame": 60, "point": [1, 1]}]
)
def test_a_wrong_prompt_is_an_error(scene, prompt):
    with pytest.raises(ValueError, match="purple"):
        prompts.find(scene[0], [BLOCKS[0] | {"prompt": prompt}])


def test_what_cannot_be_found_is_refused(scene):
    frames, _ = scene
    with pytest.raises(Refused, match="no_prompt"):
        prompts.find(frames, [BLOCKS[0] | {"label": "a wooden block"}])
    with pytest.raises(Refused, match="object_not_found"):
        prompts.find(frames, [BLOCKS[0] | {"label": "orange wooden block"}])
    with pytest.raises(Refused, match="no_prompt"):
        prompts.find(frames, [STICK, STICK | {"id": "hand"}])
    with pytest.raises(Refused, match="no_prompt"):
        prompts.find(np.repeat(frames[:1], 12, 0), [*BLOCKS, STICK])  # nothing moves


def table(*colors):
    """A wooden table with one block of each colour."""
    picture = np.full((720, 1280, 3), (150, 115, 75), np.uint8)
    for i, color in enumerate(colors):
        picture[300:440, 100 + 200 * i : 150 + 200 * i] = color
    return picture[None]


@pytest.mark.parametrize(
    ("word", "color"),
    [
        ("black", (25, 24, 22)),
        ("white", (205, 210, 235)),
        ("grey", (60, 60, 62)),
        ("brown", (72, 42, 30)),
        ("orange", (250, 165, 100)),
    ],
)
def test_plain_colours_show_by_their_brightness(word, color):
    (prompt,) = prompts.find(table((3, 87, 141), color), [{"id": "x", "label": f"{word} block", "role": "dynamic"}])[
        "x"
    ]
    assert np.abs(np.array(prompt.box) - [300, 300, 350, 440]).max() <= 2


def test_objects_of_one_colour_need_a_prompt():
    two = [{"id": name, "label": "white piece", "role": "dynamic"} for name in ("left", "right")]
    with pytest.raises(Refused, match="same_colour: left, right are all white"):
        prompts.find(table((205, 210, 235), (205, 210, 235)), two)
    with pytest.raises(Refused, match="same_colour: a, b are the same blob"):  # two words for one thing
        prompts.find(table((75, 44, 83)), [BLOCKS[0] | {"id": "a"}, BLOCKS[0] | {"id": "b", "label": "violet block"}])
    given = [two[0] | {"prompt": {"box": [100, 300, 150, 440]}}, two[1] | {"prompt": {"box": [300, 300, 350, 440]}}]
    assert len(prompts.find(table((205, 210, 235), (205, 210, 235)), given)) == 2
    with pytest.raises(Refused, match="same_colour: left, right are all white"):  # which one is meant by the second?
        prompts.find(table((205, 210, 235), (205, 210, 235)), [given[0], two[1]])


def test_a_plain_colour_must_be_there_only_once():
    with pytest.raises(Refused, match="more than one thing looks black"):
        prompts.find(
            table((25, 24, 22), (3, 87, 141), (25, 24, 22)), [{"id": "x", "label": "black block", "role": "dynamic"}]
        )
