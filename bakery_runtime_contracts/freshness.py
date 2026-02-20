"""
Freshness — execution provenance for inference outputs.

This enum is the fundamental "did inference actually run?" signal
that flows from the scheduling proxy through to every consumer.
"""

from __future__ import annotations

from enum import StrEnum


class Freshness(StrEnum):
    """Freshness metadata derived from ScheduledInferResult.did_run.

    FRESH — inference ran this frame, output is newly computed.
    CACHED — inference was skipped, output is from a previous frame.
    """

    FRESH = "fresh"
    CACHED = "cached"


__all__ = ["Freshness"]
