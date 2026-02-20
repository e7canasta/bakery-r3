"""
bakery_runtime.dependencies — Stage dependency graph and DAG utilities.

This package owns:
- DependencyPolicy, StageDependency — dependency declaration contracts
- DependencyGraph — validated DAG with topological sort
- ExecutionOrderStrategy — pluggable execution order computation
"""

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
