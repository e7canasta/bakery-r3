"""Publisher port definitions for event delivery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .envelope import EventEnvelope
from .hooks import EventSubscriber


class EventPublisher(Protocol):
    """Port for event publication adapters."""

    def publish(self, envelope: EventEnvelope) -> None:
        """Publish an event to all registered subscribers."""
        ...

    def subscribe(self, subscriber: EventSubscriber) -> None:
        """Register a subscriber."""
        ...

    def unsubscribe(self, subscriber: EventSubscriber) -> None:
        """Remove a subscriber."""
        ...


class NoOpPublisher:
    """Default publisher implementation with zero side effects."""

    def publish(self, envelope: EventEnvelope) -> None:
        del envelope

    def subscribe(self, subscriber: EventSubscriber) -> None:
        del subscriber

    def unsubscribe(self, subscriber: EventSubscriber) -> None:
        del subscriber


@dataclass(frozen=True)
class PublishError:
    """Captured subscriber error in fail-open publish mode."""

    subscriber_name: str
    error: str


class InMemoryPublisher:
    """
    In-memory publisher for tests/dev audit trails.

    By default it is fail-open: subscriber errors are collected and publish
    continues for the remaining subscribers.
    """

    def __init__(self, *, fail_open: bool = True) -> None:
        self._fail_open = fail_open
        self._subscribers: list[EventSubscriber] = []
        self.events: list[EventEnvelope] = []
        self.errors: list[PublishError] = []

    def publish(self, envelope: EventEnvelope) -> None:
        self.events.append(envelope)
        for subscriber in list(self._subscribers):
            try:
                subscriber.on_event(envelope)
            except Exception as exc:
                if self._fail_open:
                    self.errors.append(
                        PublishError(
                            subscriber_name=type(subscriber).__name__,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                else:
                    raise

    def subscribe(self, subscriber: EventSubscriber) -> None:
        if subscriber in self._subscribers:
            return
        self._subscribers.append(subscriber)

    def unsubscribe(self, subscriber: EventSubscriber) -> None:
        if subscriber in self._subscribers:
            self._subscribers.remove(subscriber)

    @property
    def subscribers(self) -> list[EventSubscriber]:
        """Return current subscribers."""
        return list(self._subscribers)
