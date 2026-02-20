"""
Policy data types for composable lens behaviors.
"""

from dataclasses import dataclass
from typing import Protocol, Tuple

import numpy as np
import supervision as sv


@dataclass(frozen=True)
class LensState:
    """Immutable snapshot of lens state for policy decisions."""

    # Current values (smoothed, actual position)
    current_center_x: float
    current_center_y: float
    current_size: float

    # Target values (where we're heading)
    target_center_x: float
    target_center_y: float
    target_size: float

    # Origin values (starting point for return-to-origin)
    origin_center_x: float
    origin_center_y: float
    origin_size: float

    # Crop dimensions (snapped to 32)
    crop_w: int
    crop_h: int


@dataclass(frozen=True)
class EdgeProximity:
    """Detection edge proximity analysis."""

    near_left: bool
    near_right: bool
    near_top: bool
    near_bottom: bool

    @property
    def has_x_pressure(self) -> bool:
        return self.near_left or self.near_right

    @property
    def has_y_pressure(self) -> bool:
        return self.near_top or self.near_bottom

    @property
    def both_x_edges(self) -> bool:
        return self.near_left and self.near_right

    @property
    def both_y_edges(self) -> bool:
        return self.near_top and self.near_bottom

    @property
    def no_pressure(self) -> bool:
        return not self.has_x_pressure and not self.has_y_pressure


class ShiftPolicy(Protocol):
    """Protocol for position shift decisions."""

    def compute_shift(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> Tuple[float, float]:
        """
        Compute X and Y shift deltas.

        Args:
            state: Current lens state (crop-space dimensions)
            edges: Edge proximity analysis
            detections: Crop-space detections
            step: Movement step size in pixels

        Returns:
            (delta_x, delta_y) position adjustments
        """
        ...


class ExpansionPolicy(Protocol):
    """Protocol for size expansion/contraction decisions."""

    def compute_expansion(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> float:
        """
        Compute size delta.

        Args:
            state: Current lens state
            edges: Edge proximity analysis
            detections: Crop-space detections
            step: Expansion step size in pixels

        Returns:
            delta_size adjustment (positive=expand, negative=contract)
        """
        ...


class ReturnPolicy(Protocol):
    """Protocol for return-to-origin behavior when no detections."""

    def compute_return(
        self,
        state: LensState,
        step: float,
    ) -> Tuple[float, float, float]:
        """
        Compute return adjustments when no detections present.

        Args:
            state: Current lens state
            step: Movement step size in pixels

        Returns:
            (delta_x, delta_y, delta_size) adjustments toward origin/target
        """
        ...
