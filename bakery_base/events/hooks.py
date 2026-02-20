"""Hook and subscriber protocols for the semantic event mesh."""

from __future__ import annotations

from typing import Protocol, TypeVar

from .envelope import EventEnvelope

TContext = TypeVar("TContext")


class EventHook(Protocol[TContext]):
    """Bidirectional event hook that can return updated context."""

    def on_event(
        self,
        envelope: EventEnvelope,
        context: TContext,
    ) -> TContext:
        """Process an event and return context for downstream processing."""
        ...


class EventSubscriber(Protocol):
    """Read-only event subscriber for telemetry and integrations."""

    def on_event(self, envelope: EventEnvelope) -> None:
        """Consume an event without mutating pipeline context."""
        ...
