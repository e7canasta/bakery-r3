"""Public API for shared base contracts used across workspace packages."""

from .detection import BoundingBox, Mask, PoseEstimation, Segmentation, Skeleton
from .events import (
    EventEnvelope,
    EventHeader,
    EventHook,
    EventKind,
    EventPublisher,
    EventSubscriber,
    HookField,
    InMemoryPublisher,
    ManifestViolationError,
    NoOpPublisher,
    PipelineHookContext,
    PipelineManifest,
    PublishError,
    SCHEMA_VERSION,
)

__all__ = [
    "BoundingBox",
    "Mask",
    "Segmentation",
    "Skeleton",
    "PoseEstimation",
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
