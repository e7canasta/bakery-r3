"""
bakery-runtime-contracts — Hardware-neutral contracts and boundary DTOs.

This package defines the interfaces and value objects that cross package
boundaries. It is the single dependency for:

- Engine adapters (implement InferenceBackend)
- Processing wrappers (implement ProcessingBackend)
- Pool managers (implement InferencePool)
- Client consumers like bakery-sense (read Freshness, HealthStatus, metrics)

Import guide:
    bakery_runtime_contracts            — All public contracts
    bakery_runtime_contracts.protocols  — Engine/backend protocols (Tier 1/2/3)
    bakery_runtime_contracts.decoded    — Model output DTOs (SegmentationDecoded, etc.)
    bakery_runtime_contracts.preprocess — Preprocessing metadata
    bakery_runtime_contracts.scheduling — SchedulePolicy protocol
    bakery_runtime_contracts.freshness  — Freshness enum
    bakery_runtime_contracts.health     — Health snapshot types
    bakery_runtime_contracts.metrics    — Metrics snapshot types
"""

# ── Tier 1/2/3 engine protocols ──────────────────────────────────────
from bakery_runtime_contracts.protocols import (
    InferenceBackend,
    ProcessingBackend,
    InferenceSlot,
    InferenceSlotUnavailable,
    InferencePool,
    PoolModelStatus,
    model_id_from_info,
)

# ── Boundary DTOs ────────────────────────────────────────────────────
from bakery_runtime_contracts.decoded import SegmentationDecoded, PoseDecoded
from bakery_runtime_contracts.preprocess import PreprocessMetadata

# ── Scheduling contract ──────────────────────────────────────────────
from bakery_runtime_contracts.scheduling import SchedulePolicy

# ── Freshness (execution provenance) ─────────────────────────────────
from bakery_runtime_contracts.freshness import Freshness

# ── Health contracts ─────────────────────────────────────────────────
from bakery_runtime_contracts.health import HealthStatus, StageHealth, RuntimeHealth

# ── Metrics contracts ────────────────────────────────────────────────
from bakery_runtime_contracts.metrics import StageMetrics, RuntimeMetrics

__all__ = [
    # Tier 1/2 engine protocols
    "InferenceBackend",
    "ProcessingBackend",
    # Tier 3 pool protocols
    "InferenceSlot",
    "InferenceSlotUnavailable",
    "InferencePool",
    "PoolModelStatus",
    "model_id_from_info",
    # Boundary DTOs
    "SegmentationDecoded",
    "PoseDecoded",
    "PreprocessMetadata",
    # Scheduling contract
    "SchedulePolicy",
    # Freshness
    "Freshness",
    # Health
    "HealthStatus",
    "StageHealth",
    "RuntimeHealth",
    # Metrics
    "StageMetrics",
    "RuntimeMetrics",
]
