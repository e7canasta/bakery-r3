"""
Backward-compatibility shim — canonical locations:
  bakery_runtime.manifest.descriptors
  bakery_runtime.manifest.pipeline_manifest
"""
# ruff: noqa: F401
from bakery_runtime.manifest.descriptors import (
    ValidationMode,
    ScheduleDescriptor,
    StageDescriptor,
    DependencyDescriptor,
    ModelManifest,
    FilterPolicyDescriptor,
)
from bakery_runtime.manifest.pipeline_manifest import (
    PipelineManifest,
    MANIFEST_SCHEMA_VERSION,
    SUPPORTED_MANIFEST_VERSIONS,
)

__all__ = [
    "ValidationMode",
    "ScheduleDescriptor",
    "StageDescriptor",
    "DependencyDescriptor",
    "ModelManifest",
    "FilterPolicyDescriptor",
    "PipelineManifest",
    "MANIFEST_SCHEMA_VERSION",
    "SUPPORTED_MANIFEST_VERSIONS",
]
