"""Which scenes the chain of `recipes/chains/things.toml` takes, all in one place: for the page that asks people before they pay, and for the
steps, whose refusals say what to film instead."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..contract import Refused


@dataclass(frozen=True)
class Condition:
    takes: str  # what has to be true of the scene
    instead: str  # what to do when it is not
    # Who finds out: a look at the video before anything is computed, only somebody who was there, or a step while it runs
    told_by: Literal["look", "person", "run"]
    must: bool = True  # False: the chain goes without it, and says how much less is known then


# The key is the code of the refusal where a step finds out
CONDITIONS = {
    "moving_camera": Condition(
        "The camera stands still.",
        "Put it on a tripod or lean it against something heavy, and do not touch it while it films.",
        "look",
    ),
    "no_start": Condition(
        "The camera looks down on the table: the upper side of a box can be seen.",
        "Film from a little higher up.",
        "run",
    ),
    "on_a_slope": Condition(
        "All of it happens on one level table or floor. Things may stand on each other, but nothing begins on a slope.",
        "Let things slide or roll on the level, or fall.",
        "run",
    ),
    "over_the_edge": Condition(
        "Nothing falls off the table or the floor on which it all happens.",
        "Let it come to rest there, or go down to the floor.",
        "look",
    ),
    "no_kind": Condition(
        "Whatever moves or is touched is a ball, a box, a can or a cup. Any other shape needs its 3D model.",
        "Say which of these it is, or give its model.",
        "look",
    ),
    "outline_off": Condition(
        "Each thing really has the shape that it is said to have, without handles, dents or loose parts.",
        "Say another shape, give its model, or take a plainer thing.",
        "run",
    ),
    "soft_things": Condition(
        "Everything is stiff and in one piece: nothing bends, breaks, flows or turns on a joint.",
        "Take solid things.",
        "person",
    ),
    "seen_through": Condition(
        "No thing is a mirror or made of clear glass.",
        "Take things that one cannot see through.",
        "person",
    ),
    "no_scale": Condition(
        "The size of one thing that lies on the table is known, or a length on the table; and that of whatever pushes from outside.",
        "Measure them, or lay a ruler or a sheet of A4 paper on the table.",
        "look",
    ),
    "lens": Condition(
        "The lens is known. Without it all that lies into the depth is a guess: in a drawn clip the lens came out 15 % off, and the things 8 to 9 cm "
        "away from their true places, though the film beside the real one looks right.",
        "Say which phone it was, or lay a sheet of A4 paper on the table, whole in the picture: its four corners, hit to a pixel, bring it to "
        "about 4 %. A single known length does not tell the lens.",
        "look",
        must=False,
    ),
    "nothing_there": Condition(
        "Every thing is large enough in the picture: at least a fortieth of its width.",
        "Go closer.",
        "look",
    ),
    "never_at_rest": Condition(
        "For a moment before the event, or for one after it, everything that can be seen lies still. Every thing is seen lying still once, but for "
        "a ball whose size is known.",
        "Film one second more before and after.",
        "look",
    ),
    "never_empty": Condition(
        "For a second the film shows the place without the things, before they come in or after all have gone. Else it is a guess what the table "
        "looks like in their shadows: under a tennis ball it was 8 of 255 levels off, and one saw the contour.",
        "Let the camera run for a second before the first thing comes in.",
        "look",
        must=False,
    ),
    "comes_in_later": Condition(
        "There is a moment before the first touch at which all things are in the picture. The simulation begins there.",
        "Let things come in one after the other only as long as nothing is touched.",
        "look",
    ),
    "held": Condition(
        "From that moment on nobody holds, guides or catches anything. A hand may let something go or throw it before.",
        "Keep hands away once things go.",
        "person",
    ),
    "too_few_frames": Condition(
        "Whatever moves or pushes is seen for at least four pictures before it touches anything.",
        "Let it come from further away, or film with 60 pictures per second.",
        "run",
    ),
    "driver_not_steady": Condition(
        "What pushes from outside goes on evenly and is not slowed down by what it pushes, like a stick on a motor.",
        "Push with something stiff, at an even speed.",
        "run",
    ),
}


def refused(code: str, what: str) -> Refused:
    """A refusal that says what is wrong and what to do about it."""
    return Refused(code, f"{what}. {CONDITIONS[code].instead}")
