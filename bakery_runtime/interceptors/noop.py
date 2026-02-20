"""
NoOpInterceptor — reference interceptor implementation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from bakery_runtime.interceptors.protocol import InterceptorContext, StageInterceptor
from bakery_runtime.core.types import StageOutput


class NoOpInterceptor:
    """Reference interceptor implementation that performs no changes."""

    def __init__(self, name: str = "noop") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def should_intercept(self, stage_name: str) -> bool:
        return True

    def pre_stage(
        self,
        frame: np.ndarray,
        stage_name: str,
        context: InterceptorContext,
    ) -> tuple[np.ndarray, None]:
        return frame, None

    def post_stage(
        self,
        output: StageOutput[Any],
        stage_name: str,
        pre_metadata: None,
        context: InterceptorContext,
    ) -> StageOutput[Any]:
        return output
