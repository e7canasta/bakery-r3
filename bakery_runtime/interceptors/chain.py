"""
InterceptorChain — manages ordered interceptor execution.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bakery_runtime.interceptors.protocol import InterceptorContext, StageInterceptor
from bakery_runtime.core.types import StageOutput


class InterceptorChain:
    """
    Manages a chain of interceptors.

    `pre_stage` hooks run in registration order.
    `post_stage` hooks run in reverse registration order.
    """

    def __init__(self) -> None:
        self._interceptors: list[StageInterceptor] = []
        self._names: set[str] = set()

    def add(self, interceptor: StageInterceptor) -> None:
        """Add an interceptor to the chain."""
        if interceptor.name in self._names:
            raise ValueError(
                f"Interceptor with name '{interceptor.name}' already registered"
            )
        self._interceptors.append(interceptor)
        self._names.add(interceptor.name)

    def remove(self, name: str) -> bool:
        """Remove an interceptor by name. Returns True when removed."""
        for index, interceptor in enumerate(self._interceptors):
            if interceptor.name == name:
                self._interceptors.pop(index)
                self._names.discard(name)
                return True
        return False

    def execute_pre_stage(
        self,
        frame: np.ndarray,
        stage_name: str,
        context: InterceptorContext,
    ) -> tuple[np.ndarray, list[tuple[StageInterceptor, Any]]]:
        """
        Execute all pre-stage hooks in registration order.

        Returns:
            Tuple of:
            - final frame after all interceptors
            - list of executed interceptors with their pre metadata
        """
        executed: list[tuple[StageInterceptor, Any]] = []
        current_frame = frame

        for interceptor in self._interceptors:
            if not interceptor.should_intercept(stage_name):
                continue
            current_frame, pre_metadata = interceptor.pre_stage(
                current_frame, stage_name, context
            )
            executed.append((interceptor, pre_metadata))

        return current_frame, executed

    def execute_post_stage(
        self,
        output: StageOutput[Any],
        stage_name: str,
        executed_pre: list[tuple[StageInterceptor, Any]],
        context: InterceptorContext,
    ) -> StageOutput[Any]:
        """Execute post-stage hooks in reverse order for proper unwinding."""
        current_output = output

        for interceptor, pre_metadata in reversed(executed_pre):
            current_output = interceptor.post_stage(
                current_output, stage_name, pre_metadata, context
            )

        return current_output

    @property
    def interceptors(self) -> list[StageInterceptor]:
        """Return a copy of registered interceptors."""
        return list(self._interceptors)

    def __len__(self) -> int:
        return len(self._interceptors)

    def __bool__(self) -> bool:
        return len(self._interceptors) > 0
