"""Public contracts for semantic milestones, events, and hooks."""

from .context import PipelineHookContext
from .envelope import EventEnvelope, EventHeader, SCHEMA_VERSION
from .hooks import EventHook, EventSubscriber
from .kinds import EventKind
from .manifest import HookField, ManifestViolationError, PipelineManifest
from .ports import EventPublisher, InMemoryPublisher, NoOpPublisher, PublishError

__all__ = [
    "EventKind",
    "EventEnvelope",
    "EventHeader",
    "SCHEMA_VERSION",
    "PipelineHookContext",
    "EventHook",
    "EventSubscriber",
    "EventPublisher",
    "NoOpPublisher",
    "InMemoryPublisher",
    "PublishError",
    "HookField",
    "PipelineManifest",
    "ManifestViolationError",
]
