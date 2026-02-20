"""
StageInterceptor protocol and InterceptorContext value object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from bakery_runtime.core.types import StageOutput


@dataclass
class InterceptorContext:
    """
    Shared mutable context for one frame processing cycle.

    Interceptors can read/write to this context to share state between
    pre_stage and post_stage, and across interceptors.
    """

    frame_id: int
    original_frame_shape: tuple[int, int, int]
    stage_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def set(self, key: str, value: Any) -> None:
        """Store a value in the context metadata bag."""
        self.metadata[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value from the context metadata bag."""
        return self.metadata.get(key, default)


@runtime_checkable
class StageInterceptor(Protocol):
    """Protocol for intercepting stage execution."""

    @property
    def name(self) -> str:
        """Unique identifier for this interceptor."""
        ...

    def should_intercept(self, stage_name: str) -> bool:
        """
        Whether this interceptor should apply to the given stage.

        Args:
            stage_name: Name of the stage about to execute.
        """
        ...

    def pre_stage(
        self,
        frame: np.ndarray,
        stage_name: str,
        context: InterceptorContext,
    ) -> tuple[np.ndarray, Any]:
        """
        Hook called before stage inference.

        Returns:
            (possibly_modified_frame, metadata_for_post_stage)
        """
        ...

    def post_stage(
        self,
        output: StageOutput[Any],
        stage_name: str,
        pre_metadata: Any,
        context: InterceptorContext,
    ) -> StageOutput[Any]:
        """
        Hook called after stage inference.

        Returns:
            Possibly modified output.
        """
        ...
