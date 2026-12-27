"""SAM 3.1 without its weights: what we ask it, and what becomes of its scores, on a synthetic clip whose masks are known."""

import cv2
import numpy as np
import pytest

from real2sim.contract import Masks, Refused, call
from real2sim.strong.sam31 import model, modules

BLOCKS = ("purple", "blue", "green", "pink", "red", "yellow")
OBJECTS = [{"id": name, "label": f"{name} wooden block", "role": "dynamic"} for name in BLOCKS]
STICK = {"id": "stick", "label": "wooden stick on a black turntable", "role": "driver"}


class Network:
    """Knows the truth. It understands the words in `names`, and follows whatever a prompt covers most of."""

    def __init__(self, truth) -> None:
        masks = truth.load("masks")
        self.frames, self.masks = truth.load("clip").read(), {name: masks.mask(name) for name in masks.ids()}
        self.names = {name: [name] for name in BLOCKS} | {"wooden block": list(BLOCKS), "wooden stick": ["stick"]}
        self.asked = {}

    def named(self, picture, words):
        frame = next(i for i, other in enumerate(self.frames) if np.array_equal(other, picture))
        found = [self.masks[name][frame] for name in self.names.get(words, [])]
        doubtful = [np.ones(picture.shape[:2], bool)]  # the whole picture: found, but not believed
        return np.array(found + doubtful), np.array([0.9] * len(found) + [0.1])

    def track(self, frames, size, prompts):
        assert frames.shape[1:] == (model.SIDE, model.SIDE, 3) and size == self.frames.shape[2:0:-1]
        self.asked = prompts
        return {name: self._scores(self._meant(prompt)) for name, prompt in prompts.items()}

    def _meant(self, prompt) -> np.ndarray:
        here = {name: mask[prompt.frame] for name, mask in self.masks.items()}
        if prompt.changed is None and prompt.box is None:
            ((x, y),) = prompt.points
            return next(self.masks[name] for name, mask in here.items() if mask[int(y), int(x)])
        area = prompt.changed
        if area is None:
            x0, y0, x1, y1 = (round(v) for v in prompt.box)
            area = np.zeros_like(here["red"])
            area[y0:y1, x0:x1] = True
        return self.masks[max(here, key=lambda name: (here[name] & area).sum() / (here[name] | area).sum())]

    @staticmethod
    def _scores(masks: np.ndarray) -> np.ndarray:
        grid = (model.GRID, model.GRID)
        parts = [cv2.resize(m.astype(np.float32), grid, interpolation=cv2.INTER_LINEAR) for m in masks]
        return np.stack(parts).astype(np.float16) * 20 - 10


@pytest.fixture
def network(truth_domino, monkeypatch) -> Network:
    made = Network(truth_domino)
    monkeypatch.setattr(model, "load", lambda: made)
    for name in ("named", "track"):
        monkeypatch.setattr(model, name, getattr(Network, name))
    return made


def test_the_module_needs_no_person_for_blocks_and_stick(network, truth_domino, tmp_path) -> None:
    call(modules.track, {"clip": truth_domino.dir("clip")}, tmp_path, {"objects": [*OBJECTS, STICK]})
    made = Masks.load(tmp_path / "masks")
    assert made.ids() == [*BLOCKS, "stick"] and made.ids("driver") == ["stick"]
    for name, truth in network.masks.items():
        both, either = (made.mask(name) & truth).sum(), (made.mask(name) | truth).sum()
        assert both / either > 0.9, name
    stick = network.asked["stick"]
    np.testing.assert_array_equal(stick.changed, network.masks["stick"][stick.frame])  # found by its name


def test_words_find_a_thing_in_their_frame(network) -> None:
    asked = [thing | {"prompt": {"frame": 5, "words": thing["id"]}} for thing in OBJECTS]
    found = modules.ask(network, network.frames, [*asked, STICK])
    for name in BLOCKS:
        assert found[name].frame == 5
        np.testing.assert_array_equal(found[name].changed, network.masks[name][5])
    assert found["stick"].frame <= 9  # still what moves before the others do, which are known by words only


@pytest.mark.parametrize(("words", "said"), [("wooden block", "6 things are"), ("cup", "nothing is")])
def test_words_that_fit_no_thing_or_several_are_refused(network, words: str, said: str) -> None:
    with pytest.raises(Refused, match=f"no_prompt: red: {said} called"):
        modules.ask(network, network.frames, [OBJECTS[4] | {"prompt": {"words": words}}])


@pytest.mark.parametrize("more", [{"box": [0, 0, 9, 9]}, {"frame": 10**6}])
def test_a_prompt_that_makes_no_sense(network, more: dict) -> None:
    with pytest.raises(ValueError, match="red: "):
        modules.ask(network, network.frames, [OBJECTS[4] | {"prompt": {"words": "red", **more}}])


def test_what_moves_and_has_no_name_gets_a_click(network) -> None:
    found = modules.ask(network, network.frames, [*OBJECTS, STICK | {"label": "whatever it is"}])["stick"]
    ((x, y),) = found.points
    assert found.changed is None and network.masks["stick"][found.frame][int(y), int(x)]


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("pointed wooden stick, held by black tape on a turning black disc", "pointed wooden stick"),
        ("wooden stick on a black turntable", "wooden stick"),
        ("cue", "cue"),
    ],
)
def test_the_name_in_a_label(label: str, name: str) -> None:
    assert modules.short(label) == name
