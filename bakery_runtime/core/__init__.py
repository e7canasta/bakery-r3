"""
bakery_runtime.core — Stage-oriented inference orchestration.

This package owns the orchestrator and its immediate domain types.
Everything else has its canonical home:

    bakery_runtime.scheduling     — Policies, ScheduledModel proxy
    bakery_runtime.dependencies   — DAG, topological sort
    bakery_runtime.observability  — Health, metrics
    bakery_runtime.manifest       — Pipeline serialization
    bakery_runtime.interceptors   — Cross-cutting stage hooks

Public API:
    NModelInference      — N-stage orchestrator
    ScheduledStage       — Named stage in the DAG
    StageRole            — Semantic stage classification
    InferenceInstance     — Protocol consumed by stage orchestrators

    SegmentationOutput   — Public segmentation DTO
    PoseOutput           — Public pose DTO
    InferenceMetadata    — Letterbox geometry for coordinate unscaling
    Freshness            — Fresh vs cached provenance enum
    StageOutput          — Typed stage output envelope
    StageEnvelope        — Stage output + operational metadata
    InferenceEnvelope    — Aggregate frame-level output
"""

# ── Orchestrator ─────────────────────────────────────────────────────
from bakery_runtime.core.nmodel_inference import NModelInference

# ── Stage contracts ──────────────────────────────────────────────────
from bakery_runtime.core.stages import ScheduledStage, StageRole
from bakery_runtime.core.protocols import InferenceInstance

# ── Output types (genuine core domain) ───────────────────────────────
from bakery_runtime.core.types import (
    InferenceMetadata,
    Freshness,
    StageOutput,
    StageEnvelope,
    InferenceEnvelope,
    SegmentationOutput,
    PoseOutput,
)

__all__ = [
    # Orchestrator
    "NModelInference",
    # Stage contracts
    "ScheduledStage",
    "StageRole",
    "InferenceInstance",
    # Output types
    "InferenceMetadata",
    "Freshness",
    "StageOutput",
    "StageEnvelope",
    "InferenceEnvelope",
    "SegmentationOutput",
    "PoseOutput",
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
