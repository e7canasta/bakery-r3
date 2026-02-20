"""Manifest contract for hookability and emitted events."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum

from .context import PipelineHookContext
from .kinds import EventKind


class HookField(StrEnum):
    """Whitelisted context fields that hooks may modify."""

    SKIP_POSE_THIS_FRAME = "skip_pose_this_frame"
    FORCE_SEGMENTATION_THIS_FRAME = "force_segmentation_this_frame"
    CONFIDENCE_OVERRIDE = "confidence_override"
    LENS_ACTION = "lens_action"
    AUDIT_TAGS = "audit_tags"
    METADATA = "metadata"


class ManifestViolationError(Exception):
    """Raised when a hook modifies a non-hookable context field."""


@dataclass(frozen=True)
class PipelineManifest:
    """
    Declares emitted events and mutable hook context fields.

    This manifest is the safety boundary between runtime pipeline behavior
    and external/adaptive hook logic.
    """

    hookable_fields: frozenset[HookField] = frozenset(
        {
            HookField.SKIP_POSE_THIS_FRAME,
            HookField.FORCE_SEGMENTATION_THIS_FRAME,
            HookField.CONFIDENCE_OVERRIDE,
            HookField.LENS_ACTION,
            HookField.AUDIT_TAGS,
            HookField.METADATA,
        }
    )
    emits: frozenset[EventKind] = frozenset(EventKind.luna_kinds())
    source: str = "luna"

    def __post_init__(self) -> None:
        context_fields = {field.name for field in fields(PipelineHookContext)}
        unknown_fields = {
            hook_field.value
            for hook_field in self.hookable_fields
            if hook_field.value not in context_fields
        }
        if unknown_fields:
            unknown_fields_str = ", ".join(sorted(unknown_fields))
            raise ValueError(
                f"Unknown hookable fields in manifest: {unknown_fields_str}"
            )

    def validate_context_change(
        self,
        before: PipelineHookContext,
        after: PipelineHookContext,
    ) -> None:
        """Raise when a hook changed a field outside manifest allow-list."""
        hookable_field_names = {field.value for field in self.hookable_fields}

        for context_field in fields(PipelineHookContext):
            field_name = context_field.name
            before_value = getattr(before, field_name)
            after_value = getattr(after, field_name)

            if before_value != after_value and field_name not in hookable_field_names:
                raise ManifestViolationError(
                    f"Hook modified non-hookable field '{field_name}'"
                )
