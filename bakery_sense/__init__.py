"""bakery-sense: Perception Port for Video Inference."""

from bakery_sense._version import __version__
from bakery_sense.context import (
    CameraContext,  # Deprecated: use FrameContext
    CameraState,  # Deprecated: use StreamState
    FrameContext,
    StreamState,
)
from bakery_sense.envelope import InferenceType, PerceptionEnvelope, StageResult
from bakery_sense.events import SenseEventEmitter
from bakery_sense.health import BackpressureConfig, BackpressureEvent, BackpressureMonitor
from bakery_sense.interceptors import SenseLensStageInterceptor
from bakery_sense.manifest import RuntimeParams, SenseManifest, StageRole, StageSpec
from bakery_sense.runtime import SenseHealth, SenseRuntime
from bakery_runtime import Device, ModelInstance
from bakery_runtime.filtering import FilterPolicy

__all__ = [
    "__version__",
    # Core runtime
    "SenseRuntime",
    "SenseHealth",
    "SenseManifest",
    "StageSpec",
    "StageRole",
    "RuntimeParams",
    # Context types (new)
    "FrameContext",
    "StreamState",
    # Context types (deprecated, for backwards compatibility)
    "CameraContext",
    "CameraState",
    # Output types
    "PerceptionEnvelope",
    "StageResult",
    "InferenceType",
    # Events
    "SenseEventEmitter",
    # Interceptors
    "SenseLensStageInterceptor",
    # Re-exports from bakery-runtime
    "ModelInstance",
    "Device",
    "FilterPolicy",
    # Health monitoring
    "BackpressureConfig",
    "BackpressureEvent",
    "BackpressureMonitor",
]
