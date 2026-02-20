"""
Backward-compatibility shim — canonical location: bakery_runtime.dependencies.graph
"""
# ruff: noqa: F401
from bakery_runtime.dependencies.graph import (
    DependencyPolicy,
    StageDependency,
    StageWithDependencies,
    ExecutionOrderStrategy,
    StableTopologicalSort,
    DependencyGraph,
)

__all__ = [
    "DependencyPolicy",
    "StageDependency",
    "StageWithDependencies",
    "ExecutionOrderStrategy",
    "StableTopologicalSort",
    "DependencyGraph",
]
