"""
Bakery Runtime - Model Inference Abstraction Layer.
====================================================

The "mecánico" (mechanic) — takes model artifacts from the catalog,
compiles them for the target device, and delivers ready-to-use instances.

Usage:
    from bakery_runtime import ModelInstance, Device
    from bakery_runtime import NModelInference
    from bakery_runtime.filtering import FilterPolicy

    # Single model
    instance = ModelInstance.from_info(model_info, device=Device.GPU)
    outputs = instance.infer(tensor)

    # Stage-oriented orchestration
    runtime = NModelInference(stages=[...])
    output = runtime.process(image, frame_id=0)

Import guide:
    bakery_runtime              — Top-level convenience (this module)
    bakery_runtime.core         — Orchestrator + output types
    bakery_runtime.scheduling   — Policies + ScheduledModel proxy
    bakery_runtime.dependencies — DAG + topological sort
    bakery_runtime.observability — Health + metrics
    bakery_runtime.manifest     — Pipeline serialization
    bakery_runtime.interceptors — Cross-cutting stage hooks
    bakery_runtime.filtering    — Post-NMS filtering
    bakery_runtime_contracts    — Backend/engine protocols (InferenceBackend, etc.)
"""

from bakery_runtime.model_instance import ModelInstance, Device
from bakery_runtime.benchmark import BenchmarkRunner, BenchmarkResult, CPUMonitor
from bakery_runtime.filtering import FilterPolicy

# ── Core orchestration ───────────────────────────────────────────────
from bakery_runtime.core import (
    NModelInference,
    ScheduledStage,
    StageRole,
    InferenceInstance,
    SegmentationOutput,
    PoseOutput,
    Freshness,
    StageOutput,
    StageEnvelope,
    InferenceEnvelope,
    InferenceMetadata,
)

# ── Scheduling (from canonical package) ──────────────────────────────
from bakery_runtime.scheduling import (
    ScheduledModel,
    ScheduledInferResult,
    SchedulePolicy,
    ConditionalSchedule,
    ScheduleContext,
    InferenceContext,
    LegacyScheduleAdapter,
    FixedInterval,
    AlwaysRun,
    TimeBasedSchedule,
    UpstreamTriggeredSchedule,
    CompositeSchedule,
)

# ── Observability (from canonical package) ───────────────────────────
from bakery_runtime.observability import (
    HealthStatus,
    StageHealth,
    RuntimeHealth,
    StageMetrics,
    RuntimeMetrics,
)

# ── Manifest (from canonical package) ────────────────────────────────
from bakery_runtime.manifest import PipelineManifest, ModelManifest

# ── Preprocessing / Postprocessing ───────────────────────────────────
from bakery_runtime.processing.image import PreprocessResult, PreprocessMetadata
from bakery_runtime.processing.postprocessors import (
    Postprocessor,
    OutputSpec,
    SegmentationPostprocessor,
    PosePostprocessor,
)

__all__ = [
    # Model instance
    "ModelInstance",
    "Device",
    "FilterPolicy",
    # Benchmark
    "BenchmarkRunner",
    "BenchmarkResult",
    "CPUMonitor",
    # Core orchestration
    "NModelInference",
    "ScheduledStage",
    "StageRole",
    "InferenceInstance",
    "SegmentationOutput",
    "PoseOutput",
    "Freshness",
    "StageOutput",
    "StageEnvelope",
    "InferenceEnvelope",
    "InferenceMetadata",
    # Scheduling
    "ScheduledModel",
    "ScheduledInferResult",
    "SchedulePolicy",
    "ConditionalSchedule",
    "ScheduleContext",
    "InferenceContext",
    "LegacyScheduleAdapter",
    "FixedInterval",
    "AlwaysRun",
    "TimeBasedSchedule",
    "UpstreamTriggeredSchedule",
    "CompositeSchedule",
    # Observability
    "HealthStatus",
    "StageHealth",
    "RuntimeHealth",
    "StageMetrics",
    "RuntimeMetrics",
    # Manifest
    "PipelineManifest",
    "ModelManifest",
    # Preprocessing
    "PreprocessResult",
    "PreprocessMetadata",
    # Postprocessors
    "Postprocessor",
    "OutputSpec",
    "SegmentationPostprocessor",
    "PosePostprocessor",
]

# Public API stability contract
STABILITY_MATRIX = {
    "stable": tuple(__all__),
    "experimental": (),
    "internal": (
        "StageDecoded",
        "ScheduledStage",
        "StageFilterRegistry",
        "SegmentationStageFilter",
        "PoseStageFilter",
    ),
}
