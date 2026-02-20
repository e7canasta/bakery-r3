"""Pipeline manifest and runtime parameters for bakery-sense."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Sequence


class StageRole(StrEnum):
    """Known stage roles for semantic identification."""

    SEGMENTATION = "segmentation"
    POSE = "pose"
    DETECTION = "detection"
    CLASSIFICATION = "classification"
    CUSTOM = "custom"


@dataclass(frozen=True)
class StageSpec:
    """Specification for a single stage in the perception pipeline."""

    name: str
    role: StageRole
    model_path: str
    input_shape: tuple[int, int]
    default_interval: int = 1
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Stage name cannot be empty")

        if len(self.input_shape) != 2:
            raise ValueError(f"Invalid input shape: {self.input_shape}")

        if self.input_shape[0] <= 0 or self.input_shape[1] <= 0:
            raise ValueError(f"Invalid input shape: {self.input_shape}")

        if self.default_interval < 1:
            raise ValueError(f"Interval must be >= 1, got {self.default_interval}")

        if not isinstance(self.dependencies, tuple):
            object.__setattr__(self, "dependencies", tuple(self.dependencies))


@dataclass(frozen=True)
class SenseManifest:
    """Immutable manifest describing the DAG structure for SenseRuntime."""

    manifest_id: str
    version: str
    stages: tuple[StageSpec, ...]
    max_latency_ms: float = 100.0
    target_throughput_fps: float = 30.0

    def __post_init__(self) -> None:
        if not self.manifest_id:
            raise ValueError("manifest_id cannot be empty")

        if not self.stages:
            raise ValueError("Manifest must have at least one stage")

        names = [stage.name for stage in self.stages]
        if len(names) != len(set(names)):
            raise ValueError("Stage names must be unique")

        known = set(names)
        for stage in self.stages:
            for dependency in stage.dependencies:
                if dependency not in known:
                    raise ValueError(
                        f"Stage '{stage.name}' depends on unknown stage '{dependency}'"
                    )

    @property
    def stage_names(self) -> tuple[str, ...]:
        return tuple(stage.name for stage in self.stages)

    def get_stage(self, name: str) -> StageSpec:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(f"Stage '{name}' not found in manifest")

    @classmethod
    def simple(
        cls,
        manifest_id: str,
        stages: Sequence[StageSpec],
        version: str = "1.0.0",
    ) -> "SenseManifest":
        return cls(
            manifest_id=manifest_id,
            version=version,
            stages=tuple(stages),
        )


@dataclass
class RuntimeParams:
    """Mutable operational parameters that can be hot-updated at runtime."""

    gop_size: int = 30
    schedule_intervals: dict[str, int] = field(default_factory=dict)
    confidence_thresholds: dict[str, float] = field(default_factory=dict)
    global_confidence: float = 0.25
    scene_stability_threshold: float = 0.15
    lens_enabled: bool = True

    def get_interval(self, stage_name: str, default: int = 1) -> int:
        return self.schedule_intervals.get(stage_name, default)

    def get_confidence(self, stage_name: str) -> float:
        return self.confidence_thresholds.get(stage_name, self.global_confidence)

    def with_updates(self, **kwargs: object) -> "RuntimeParams":
        return replace(self, **kwargs)
