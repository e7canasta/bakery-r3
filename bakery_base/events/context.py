"""Hook context contract for semantic pipeline adaptations."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class PipelineHookContext:
    """
    Immutable context passed through hook chains.

    Hooks return a new context rather than mutating the current instance.
    """

    skip_pose_this_frame: bool = False
    force_segmentation_this_frame: bool = False
    confidence_override: float | None = None
    lens_action: str | None = None
    audit_tags: frozenset[str] = frozenset()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.confidence_override is not None and not (
            0.0 <= self.confidence_override <= 1.0
        ):
            raise ValueError(
                "confidence_override must be in [0, 1] when provided"
            )
        if self.lens_action is not None and not self.lens_action.strip():
            raise ValueError("lens_action must be non-empty when provided")

        object.__setattr__(self, "audit_tags", frozenset(self.audit_tags))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def reset_frame_hints(self) -> "PipelineHookContext":
        """Return a copy with per-frame hint fields reset."""
        return replace(
            self,
            skip_pose_this_frame=False,
            force_segmentation_this_frame=False,
            confidence_override=None,
            lens_action=None,
        )
