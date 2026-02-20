"""
Scheduling protocol contracts.

These define the extension points for pluggable scheduling policies.
Concrete implementations (FixedInterval, AlwaysRun, etc.) live in
bakery_runtime.scheduling.policies.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class SchedulePolicy(Protocol):
    """
    Determines whether a model should run on a given frame.

    This is the base scheduling contract. Implementations decide
    when inference should execute vs when cached results are acceptable.

    Contract:
        - Pure function of frame_id (no side effects)
        - frame_id is monotonically increasing in normal operation
        - Must be deterministic for the same frame_id

    Examples:
        - FixedInterval(5): runs every 5th frame
        - AlwaysRun(): runs on every frame
    """

    def should_run(self, frame_id: int) -> bool:
        """Return True if inference should run for this frame."""
        ...


__all__ = ["SchedulePolicy"]
