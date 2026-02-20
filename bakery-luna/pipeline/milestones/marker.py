"""Milestone marker and hook loop for semantic workflow events."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from bakery_base.events import (
    EventEnvelope,
    EventHeader,
    EventHook,
    EventKind,
    EventPublisher,
    ManifestViolationError,
    NoOpPublisher,
    PipelineHookContext,
    PipelineManifest,
    SCHEMA_VERSION,
)


class MilestoneMarker:
    """
    Emits semantic milestones and executes bidirectional hooks.

    Hook failures and publisher failures are fail-open by design in the hot path.
    """

    def __init__(
        self,
        run_id: str,
        *,
        hooks: list[EventHook[PipelineHookContext]] | None = None,
        publisher: EventPublisher | None = None,
        manifest: PipelineManifest | None = None,
        camera_id: str | None = None,
    ) -> None:
        self._run_id = run_id
        self._hooks = hooks or []
        self._publisher = publisher or NoOpPublisher()
        self._manifest = manifest or PipelineManifest()
        self._camera_id = camera_id
        self._context = PipelineHookContext()

    @property
    def context(self) -> PipelineHookContext:
        """Current hook context."""
        return self._context

    def mark(
        self,
        kind: EventKind,
        payload: dict[str, Any],
        *,
        frame_id: int | None = None,
    ) -> PipelineHookContext:
        """Emit a milestone, run hooks, validate context, and publish."""
        if kind not in self._manifest.emits:
            raise ValueError(f"Event kind '{kind}' is not declared in manifest emits")

        envelope = EventEnvelope(
            header=EventHeader(
                event_id=str(uuid4()),
                kind=kind,
                run_id=self._run_id,
                schema_version=SCHEMA_VERSION,
                timestamp_utc=datetime.now(timezone.utc),
                source=self._manifest.source,
                camera_id=self._camera_id,
                frame_id=frame_id,
            ),
            payload=payload,
        )

        current_context = self._context
        for hook in self._hooks:
            try:
                next_context = hook.on_event(envelope, current_context)
                self._manifest.validate_context_change(current_context, next_context)
                current_context = next_context
            except ManifestViolationError:
                raise
            except Exception:
                # Fail-open on hook failures to protect frame processing.
                continue

        self._context = current_context

        try:
            self._publisher.publish(envelope)
        except Exception:
            # Fail-open publisher path.
            pass

        return self._context

    def reset_frame_context(self) -> None:
        """Reset frame-scoped hints for the next frame."""
        self._context = self._context.reset_frame_hints()
