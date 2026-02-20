"""
Backward-compatibility shim — canonical location: bakery_runtime.scheduling.proxy
"""
# ruff: noqa: F401
from bakery_runtime.scheduling.proxy import ScheduledModel, ScheduledInferResult

__all__ = ["ScheduledModel", "ScheduledInferResult"]
