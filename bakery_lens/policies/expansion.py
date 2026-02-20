"""
Expansion policies for adaptive lens sizing.
"""

import numpy as np
import supervision as sv

from ._types import EdgeProximity, LensState


def _move_toward(current: float, target: float, step: float) -> float:
    """Helper to move a value toward target by at most step."""
    diff = target - current
    if abs(diff) <= 1.0:
        return 0.0
    return min(abs(diff), step) * np.sign(diff)


class EdgePressureExpansionPolicy:
    """
    Expand when both edges have pressure on any axis.

    This is the default policy. When detections press against both
    left+right or both top+bottom, the crop expands to contain them.
    Contracts when no edge pressure and size > origin.
    """

    def compute_expansion(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> float:
        needs_expand = edges.both_x_edges or edges.both_y_edges

        if needs_expand:
            return step

        # Decay toward origin when no edge pressure
        if edges.no_pressure and state.current_size > state.origin_size:
            return _move_toward(state.current_size, state.origin_size, step)

        return 0.0


class BoundingBoxCoveragePolicy:
    """
    Expand/contract to cover all detections with margin.

    Sizes the crop to fit the bounding box of all detections
    plus a configurable margin. More precise than edge-pressure
    but can be sensitive to outlier detections.
    """

    def __init__(self, margin: float = 0.1):
        """
        Args:
            margin: Fraction of extra space around detections (0.1 = 10%)
        """
        self.margin = margin

    def compute_expansion(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> float:
        if len(detections) == 0:
            # Decay to origin when no detections
            if state.current_size > state.origin_size:
                return _move_toward(state.current_size, state.origin_size, step)
            return 0.0

        # Compute bounding box of all detections
        min_x = float(np.min(detections.xyxy[:, 0]))
        max_x = float(np.max(detections.xyxy[:, 2]))
        min_y = float(np.min(detections.xyxy[:, 1]))
        max_y = float(np.max(detections.xyxy[:, 3]))

        bbox_w = max_x - min_x
        bbox_h = max_y - min_y
        required_size = max(bbox_w, bbox_h) * (1 + self.margin)

        # Don't go below origin size
        required_size = max(required_size, state.origin_size)

        return _move_toward(state.current_size, required_size, step)


class NoExpansionPolicy:
    """
    Never expand or contract. Fixed size.

    Useful when you want position shifting but fixed crop dimensions.
    """

    def compute_expansion(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> float:
        return 0.0
