"""
bakery_runtime.observability.metrics — Metrics contracts and internal collector.

Value objects (StageMetrics, RuntimeMetrics) come from contracts.
MetricsCollector is the internal mutable accumulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

# ── Canonical contracts ──────────────────────────────────────────────
from bakery_runtime_contracts.metrics import StageMetrics, RuntimeMetrics


# ── Internal collector (implementation-only) ─────────────────────────

@dataclass
class _MutableStageMetrics:
    """Internal mutable state for one stage's counters."""

    total_runs: int = 0
    total_skips: int = 0
    total_latency_ms: float = 0.0
    min_latency_ms: float = 0.0
    max_latency_ms: float = 0.0

    def record_run(self, latency_ms: float) -> None:
        self.total_runs += 1
        self.total_latency_ms += latency_ms
        if self.total_runs == 1:
            self.min_latency_ms = latency_ms
            self.max_latency_ms = latency_ms
            return
        self.min_latency_ms = min(self.min_latency_ms, latency_ms)
        self.max_latency_ms = max(self.max_latency_ms, latency_ms)

    def record_skip(self) -> None:
        self.total_skips += 1

    def reset(self) -> None:
        self.total_runs = 0
        self.total_skips = 0
        self.total_latency_ms = 0.0
        self.min_latency_ms = 0.0
        self.max_latency_ms = 0.0


class MetricsCollector:
    """Internal accumulator that serves as single source of truth for metrics."""

    __slots__ = ("_stage_metrics", "_total_frames", "_total_latency_ms")

    def __init__(self, stage_names: Sequence[str]) -> None:
        self._stage_metrics = {
            name: _MutableStageMetrics() for name in stage_names
        }
        self._total_frames = 0
        self._total_latency_ms = 0.0

    def record_stage(self, name: str, latency_ms: float, did_run: bool) -> None:
        metrics = self._stage_metrics[name]
        if did_run:
            metrics.record_run(latency_ms)
            return
        metrics.record_skip()

    def record_frame(self, latency_ms: float) -> None:
        self._total_frames += 1
        self._total_latency_ms += latency_ms

    def snapshot(self) -> RuntimeMetrics:
        return RuntimeMetrics(
            total_frames=self._total_frames,
            total_latency_ms=self._total_latency_ms,
            stages={
                name: StageMetrics(
                    total_runs=state.total_runs,
                    total_skips=state.total_skips,
                    total_latency_ms=state.total_latency_ms,
                    min_latency_ms=state.min_latency_ms,
                    max_latency_ms=state.max_latency_ms,
                )
                for name, state in self._stage_metrics.items()
            },
        )

    def reset(self) -> None:
        for state in self._stage_metrics.values():
            state.reset()
        self._total_frames = 0
        self._total_latency_ms = 0.0

    def stage_runs(self, name: str) -> int:
        return self._stage_metrics[name].total_runs

    @property
    def total_frames(self) -> int:
        return self._total_frames


__all__ = ["StageMetrics", "RuntimeMetrics", "MetricsCollector"]
