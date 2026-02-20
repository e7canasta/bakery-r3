"""
bakery_runtime.manifest — Serializable pipeline topology descriptors.

This package owns:
- PipelineManifest — complete serializable pipeline description
- StageDescriptor, ModelManifest, ScheduleDescriptor — component descriptors
- FilterPolicyDescriptor, DependencyDescriptor — policy descriptors
- Serialization / deserialization (to_dict / from_dict)
"""

from bakery_runtime.manifest.descriptors import (
    ValidationMode,
    ScheduleDescriptor,
    StageDescriptor,
    DependencyDescriptor,
    ModelManifest,
    FilterPolicyDescriptor,
)
from bakery_runtime.manifest.pipeline_manifest import PipelineManifest

__all__ = [
    "ValidationMode",
    "ScheduleDescriptor",
    "StageDescriptor",
    "DependencyDescriptor",
    "ModelManifest",
    "FilterPolicyDescriptor",
    "PipelineManifest",
]
