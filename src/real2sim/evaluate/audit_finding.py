"""What a check of the audit answers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Finding:
    kept: bool | None  # None: these inputs cannot tell
    said: str
    numbers: dict[str, float] = field(default_factory=dict)
