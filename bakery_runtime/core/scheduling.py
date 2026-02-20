"""
Backward-compatibility shim — canonical location: bakery_runtime.scheduling.policies
"""
# ruff: noqa: F401
from bakery_runtime.scheduling.policies import (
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
    should_run_with_context,
)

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
]
