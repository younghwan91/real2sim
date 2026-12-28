"""Draws what the engine computed as the clip's camera would have filmed it."""

from .crash import crash_layers
from .layers import layers
from .paint import Paint, fit_paint, without_plate

__all__ = ["Paint", "crash_layers", "fit_paint", "layers", "without_plate"]
