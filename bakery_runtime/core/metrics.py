"""
Backward-compatibility shim — canonical location: bakery_runtime.observability.metrics
"""
# ruff: noqa: F401
from bakery_runtime.observability.metrics import (
    StageMetrics,
    RuntimeMetrics,
    MetricsCollector,
    _MutableStageMetrics,
)

__all__ = ["StageMetrics", "RuntimeMetrics", "MetricsCollector"]
