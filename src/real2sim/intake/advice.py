"""What to tell the owner of a clip that cannot be used: the reason in plain words, and what to film instead."""

from __future__ import annotations

from ..contract import Refused

STAND = "Put the phone on a tripod or lean it against something heavy, and do not touch it while it films."
START = (
    "Film one second in which nothing moves, then the event, then one second in which everything has come to rest again. "
    "Let something start it that is no hand and that does not slow down when it pushes: a stick on a turntable."
)
ADVICE = {
    "unreadable": "Send the file as the camera wrote it.",
    "hdr": "Switch HDR video off (iPhone: Settings, Camera, Record Video) and film it again.",
    "too_short": START,
    "too_long": "Cut it down to the event with a second before and after it; one take, no other editing.",
    "slow_motion": "Film it at the normal speed of the camera, 30 or 60 pictures per second.",
    "too_dark": "Film it in daylight or with the lamps on.",
    "cut": "Send one uncut take.",
    "repeated_frames": "Send the file as the camera wrote it, not a screen recording or a copy from a messenger.",
    "moving_camera": STAND,
    "hand": "Keep hands and arms out of the picture from one second before the first thing moves until all is at rest. "
    + START,
    "already_moving": START,
    "nothing_moves": START,
    "no_event": START,
    "too_small": "Go closer: the things that move should fill at least a third of the width of the picture.",
}


def refusal(error: Refused) -> str:
    return f"This clip cannot be used ({error.code}): {error.detail}.\n{ADVICE[error.code]}"
