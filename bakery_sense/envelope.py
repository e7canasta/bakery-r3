"""Perception output envelope for bakery-sense."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class InferenceType(StrEnum):
    """Type of inference that produced a stage result."""

    FULL = "full"
    CACHED = "cached"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class StageResult:
    """Result for a single stage, with provenance metadata."""

    name: str
    role: str
    output: Any
    inference_type: InferenceType
    latency_ms: float
    source_frame_id: int
    metadata: Any | None = None

    @property
    def is_fresh(self) -> bool:
        return self.inference_type == InferenceType.FULL

    @property
    def is_cached(self) -> bool:
        return self.inference_type == InferenceType.CACHED

    @property
    def age_frames(self) -> int:
        # Requires current frame_id to compute accurately.
        return 0


@dataclass(frozen=True)
class PerceptionEnvelope:
    """Rich output DTO returned by SenseRuntime.sense()."""

    stream_id: str
    frame_id: int
    timestamp: datetime
    stages: dict[str, StageResult]
    inference_type: InferenceType
    max_cache_age_frames: int
    scene_stability: float
    total_latency_ms: float
    stages_executed: int
    stages_cached: int
    manifest_id: str
    manifest_version: str

    @property
    def camera_id(self) -> str:
        """DEPRECATED: Use stream_id instead."""
        import warnings

        warnings.warn(
            "PerceptionEnvelope.camera_id is deprecated. Use stream_id instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.stream_id

    def stage(self, name: str) -> StageResult:
        if name not in self.stages:
            raise KeyError(f"Stage '{name}' not found in envelope")
        return self.stages[name]

    def output(self, name: str) -> Any:
        return self.stage(name).output

    def is_stage_fresh(self, name: str) -> bool:
        return self.stage(name).is_fresh

    @property
    def stage_names(self) -> list[str]:
        return list(self.stages.keys())

    @property
    def cache_hit_rate(self) -> float:
        total = self.stages_executed + self.stages_cached
        return self.stages_cached / total if total > 0 else 0.0

    @property
    def any_fresh(self) -> bool:
        return self.inference_type == InferenceType.FULL

    @classmethod
    def from_runtime_envelope(
        cls,
        runtime_envelope: Any,
        *,
        stream_id: str,
        frame_id: int,
        manifest: Any,
        scene_stability: float,
        timestamp: datetime | None = None,
    ) -> "PerceptionEnvelope":
        """Create PerceptionEnvelope from runtime envelope.

        Args:
            runtime_envelope: InferenceEnvelope from NModelInference
            stream_id: Identifier of the stream that produced this frame
            frame_id: Sequential frame identifier
            manifest: SenseManifest describing the pipeline
            scene_stability: Current scene stability score (0.0-1.0)
            timestamp: Optional timestamp for the frame. If not provided,
                uses datetime.now() (less precise, post-inference).

        Returns:
            PerceptionEnvelope with all stage results and metadata
        """
        from bakery_runtime.core.types import Freshness

        stages: dict[str, StageResult] = {}
        max_cache_age = 0

        for name, stage_env in runtime_envelope.stages.items():
            stage_type = (
                InferenceType.FULL
                if stage_env.freshness == Freshness.FRESH
                else InferenceType.CACHED
            )
            cache_age = max(0, frame_id - stage_env.source_frame_id)
            max_cache_age = max(max_cache_age, cache_age)
            stages[name] = StageResult(
                name=name,
                role=stage_env.role,
                output=stage_env.value,
                inference_type=stage_type,
                latency_ms=stage_env.latency_ms,
                source_frame_id=stage_env.source_frame_id,
                metadata=getattr(stage_env, "metadata", None),
            )

        aggregate_type = (
            InferenceType.FULL
            if any(stage.is_fresh for stage in stages.values())
            else InferenceType.CACHED
        )

        return cls(
            stream_id=stream_id,
            frame_id=frame_id,
            timestamp=timestamp or datetime.now(),
            stages=stages,
            inference_type=aggregate_type,
            max_cache_age_frames=max_cache_age,
            scene_stability=scene_stability,
            total_latency_ms=runtime_envelope.total_latency_ms,
            stages_executed=runtime_envelope.stages_executed,
            stages_cached=runtime_envelope.stages_cached,
            manifest_id=manifest.manifest_id,
            manifest_version=manifest.version,
        )
