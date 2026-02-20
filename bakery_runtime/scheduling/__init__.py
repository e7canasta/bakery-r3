"""
bakery_runtime.scheduling — Scheduling policies and transparent caching proxy.

SchedulePolicy protocol is defined in bakery_runtime_contracts.scheduling.
Concrete implementations and the ScheduledModel proxy live here.
"""

# SchedulePolicy comes from contracts (source of truth)
from bakery_runtime_contracts.scheduling import SchedulePolicy

from bakery_runtime.scheduling.policies import (
    ConditionalSchedule,
    ScheduleContext,
    InferenceContext,
    LegacyScheduleAdapter,
    FixedInterval,
    AlwaysRun,
    TimeBasedSchedule,
    UpstreamTriggeredSchedule,
    CompositeSchedule,
    should_run_with_context,
)
from bakery_runtime.scheduling.proxy import ScheduledModel, ScheduledInferResult

__all__ = [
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
    "should_run_with_context",
    "ScheduledModel",
    "ScheduledInferResult",
]
