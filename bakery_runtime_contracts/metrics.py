"""
Runtime metrics contracts — immutable snapshots for observability.

These value objects define the metrics reporting interface between
the runtime and its consumers. Internal collectors live in
bakery_runtime.observability.metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class StageMetrics:
    """Immutable metrics snapshot for a single stage."""

    total_runs: int
    total_skips: int
    total_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float

    @property
    def avg_latency_ms(self) -> float:
        if self.total_runs == 0:
            return 0.0
        return self.total_latency_ms / self.total_runs

    @property
    def cache_hit_rate(self) -> float:
        total = self.total_runs + self.total_skips
        if total == 0:
            return 0.0
        return self.total_skips / total


@dataclass(frozen=True)
class RuntimeMetrics:
    """Immutable runtime-level metrics snapshot."""

    total_frames: int
    total_latency_ms: float
    stages: Dict[str, StageMetrics]

    @property
    def avg_frame_latency_ms(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.total_latency_ms / self.total_frames

    @property
    def throughput_fps(self) -> float:
        if self.total_latency_ms <= 0:
            return 0.0
        return self.total_frames / (self.total_latency_ms / 1000.0)


__all__ = ["StageMetrics", "RuntimeMetrics"]
