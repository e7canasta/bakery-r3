"""
Return policies for lens behavior when no detections are present.
"""

from typing import Tuple

import numpy as np

from ._types import LensState


def _move_toward(current: float, target: float, step: float) -> float:
    """Helper to move a value toward target by at most step."""
    diff = target - current
    if abs(diff) <= 1.0:
        return 0.0
    return min(abs(diff), step) * np.sign(diff)


class ReturnToOriginPolicy:
    """
    Return to initial position and size when no detections.

    This is the default policy. The crop gradually moves back to
    where it started (origin_center_x, origin_center_y, origin_size).
    Useful for surveillance scenarios where you want a default view.

    Note: Uses TARGET values (not current) because we're computing
    deltas to apply to targets.
    """

    def compute_return(
        self,
        state: LensState,
        step: float,
    ) -> Tuple[float, float, float]:
        # Use target values since we're updating targets
        dx = _move_toward(state.target_center_x, state.origin_center_x, step)
        dy = _move_toward(state.target_center_y, state.origin_center_y, step)
        ds = _move_toward(state.target_size, state.origin_size, step)

        return float(dx), float(dy), float(ds)


class ReturnToCenterPolicy:
    """
    Return to frame center when no detections.

    The crop moves to the center of the frame (not necessarily
    where it started). Size returns to origin_size.
    """

    def __init__(self, frame_w: int, frame_h: int):
        """
        Args:
            frame_w: Frame width to compute center
            frame_h: Frame height to compute center
        """
        self.frame_center_x = frame_w / 2
        self.frame_center_y = frame_h / 2

    def compute_return(
        self,
        state: LensState,
        step: float,
    ) -> Tuple[float, float, float]:
        # Use target values since we're updating targets
        dx = _move_toward(state.target_center_x, self.frame_center_x, step)
        dy = _move_toward(state.target_center_y, self.frame_center_y, step)
        ds = _move_toward(state.target_size, state.origin_size, step)

        return float(dx), float(dy), float(ds)


class NoReturnPolicy:
    """
    Stay in place when no detections.

    The crop maintains its last position and size.
    Useful for continuous tracking scenarios where you don't
    want the crop to drift back when subjects temporarily leave.
    """

    def compute_return(
        self,
        state: LensState,
        step: float,
    ) -> Tuple[float, float, float]:
        return 0.0, 0.0, 0.0
