"""
Shift policies for adaptive lens positioning.
"""

from typing import Tuple

import numpy as np
import supervision as sv

from ._types import EdgeProximity, LensState


class EdgeShiftPolicy:
    """
    Shift toward edge with detection pressure.

    This is the default policy. When detections are near an edge,
    the crop window shifts in that direction to keep them in frame.
    Does NOT shift when both edges have pressure (that's expansion territory).
    """

    def compute_shift(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> Tuple[float, float]:
        dx, dy = 0.0, 0.0

        # X axis: only shift if NOT both edges (that's expansion territory)
        if edges.near_left and not edges.near_right:
            dx = -step
        elif edges.near_right and not edges.near_left:
            dx = step

        # Y axis: same logic
        if edges.near_top and not edges.near_bottom:
            dy = -step
        elif edges.near_bottom and not edges.near_top:
            dy = step

        return dx, dy


class CentroidTrackPolicy:
    """
    Shift to center the detection centroid in the crop.

    Useful for keeping subjects centered rather than reacting to edges.
    Includes a deadzone to prevent micro-adjustments.
    """

    def __init__(self, deadzone: float = 0.1):
        """
        Args:
            deadzone: Fraction of crop where no shift occurs (0.1 = 10% center zone)
        """
        self.deadzone = deadzone

    def compute_shift(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> Tuple[float, float]:
        if len(detections) == 0:
            return 0.0, 0.0

        # Compute centroid of all detection centers
        centers_x = (detections.xyxy[:, 0] + detections.xyxy[:, 2]) / 2
        centers_y = (detections.xyxy[:, 1] + detections.xyxy[:, 3]) / 2
        centroid_x = float(np.mean(centers_x))
        centroid_y = float(np.mean(centers_y))

        # Target: center of crop
        target_x = state.crop_w / 2
        target_y = state.crop_h / 2

        # Deadzone check (in pixels)
        deadzone_px_x = state.crop_w * self.deadzone
        deadzone_px_y = state.crop_h * self.deadzone

        diff_x = centroid_x - target_x
        diff_y = centroid_y - target_y

        dx = 0.0
        dy = 0.0

        if abs(diff_x) > deadzone_px_x:
            dx = min(abs(diff_x), step) * np.sign(diff_x)

        if abs(diff_y) > deadzone_px_y:
            dy = min(abs(diff_y), step) * np.sign(diff_y)

        return float(dx), float(dy)


class NoShiftPolicy:
    """
    Never shift position.

    Useful for fixed camera setups where only zoom/expansion is desired.
    """

    def compute_shift(
        self,
        state: LensState,
        edges: EdgeProximity,
        detections: sv.Detections,
        step: float,
    ) -> Tuple[float, float]:
        return 0.0, 0.0
