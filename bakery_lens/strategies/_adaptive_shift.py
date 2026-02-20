"""
Adaptive shift lens strategy with composable policies.
"""

import os
from typing import Optional, Tuple, Union

import supervision as sv

from ..config import FocusLensConfig
from ..policies import (
    EdgePressureExpansionPolicy,
    EdgeProximity,
    EdgeShiftPolicy,
    ExpansionPolicy,
    LensState,
    NoExpansionPolicy,
    ReturnPolicy,
    ReturnToOriginPolicy,
    ShiftPolicy,
)

DEBUG_LENS = os.environ.get("BAKERY_DEBUG_LENS", "").lower() in ("1", "true")


class AdaptiveShiftLensStrategy:
    """
    Adaptive shift strategy with composable policies.

    Dynamically adjusts crop position and size based on detection feedback.
    Behavior is customizable via three pluggable policies:
    - ShiftPolicy: How to move the crop (edge-based, centroid-tracking, etc.)
    - ExpansionPolicy: How to resize the crop (edge-pressure, bounding-box, etc.)
    - ReturnPolicy: What to do when no detections (return-to-origin, stay put, etc.)

    Default policies match the original hardcoded behavior for backwards compatibility.
    """

    def __init__(
        self,
        config: FocusLensConfig,
        shift_policy: Optional[ShiftPolicy] = None,
        expansion_policy: Optional[ExpansionPolicy] = None,
        return_policy: Optional[ReturnPolicy] = None,
    ):
        """
        Initialize adaptive shift strategy.

        Args:
            config: Lens configuration
            shift_policy: Policy for position shifting (default: EdgeShiftPolicy)
            expansion_policy: Policy for size changes (default: EdgePressureExpansionPolicy
                              if allow_expand=True, else NoExpansionPolicy)
            return_policy: Policy for no-detection behavior (default: ReturnToOriginPolicy)
        """
        self.config = config

        # X axis state
        self.current_center_x: Optional[float] = None
        self.target_center_x: Optional[float] = None
        self.origin_center_x: Optional[float] = None

        # Y axis state
        self.current_center_y: Optional[float] = None
        self.target_center_y: Optional[float] = None
        self.origin_center_y: Optional[float] = None

        # Size state
        self.current_size: Optional[float] = None
        self.target_size: Optional[float] = None
        self.origin_size: float = float(config.focus_size)

        # Parameters
        self.edge_threshold = config.edge_threshold
        self.shift_step = config.shift_step
        self.smoothing = config.smoothing

        # Composable policies (defaults match original hardcoded behavior)
        self.shift_policy: ShiftPolicy = shift_policy or EdgeShiftPolicy()
        self.expansion_policy: ExpansionPolicy = expansion_policy or (
            EdgePressureExpansionPolicy() if config.allow_expand else NoExpansionPolicy()
        )
        self.return_policy: ReturnPolicy = return_policy or ReturnToOriginPolicy()

    def compute_crop_params(self, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        """Compute crop parameters with adaptive shift and expand."""
        base_size = self.config.focus_size

        # Initialize state if first frame
        if self.current_center_x is None:
            # X center
            if self.config.focus_x is None:
                initial_x = max(0, (frame_w - base_size) // 2)
            else:
                initial_x = self.config.focus_x

            self.current_center_x = float(initial_x + base_size / 2)
            self.target_center_x = self.current_center_x
            self.origin_center_x = self.current_center_x

            # Y center
            if self.config.focus_y is None:
                initial_y = max(0, (frame_h - base_size) // 2)
            else:
                initial_y = self.config.focus_y

            self.current_center_y = float(initial_y + base_size / 2)
            self.target_center_y = self.current_center_y
            self.origin_center_y = self.current_center_y

            # Size
            self.current_size = float(base_size)
            self.target_size = float(base_size)

        # Apply smoothing to X
        self.current_center_x = (
            self.current_center_x * self.smoothing
            + self.target_center_x * (1 - self.smoothing)
        )
        # Apply smoothing to Y
        self.current_center_y = (
            self.current_center_y * self.smoothing
            + self.target_center_y * (1 - self.smoothing)
        )
        # Apply smoothing to size
        self.current_size = (
            self.current_size * self.smoothing
            + self.target_size * (1 - self.smoothing)
        )

        # Calculate derived values, snapped to multiples of 32 (model input requirement)
        current_w = max(32, (int(self.current_size) // 32) * 32)
        current_h = current_w

        # Convert center to origin (top-left)
        focus_x = int(self.current_center_x - current_w / 2)
        focus_y = int(self.current_center_y - current_h / 2)

        # Clamp to frame boundaries
        if current_w > frame_w:
            current_w = frame_w
            focus_x = 0
        else:
            focus_x = max(0, min(focus_x, frame_w - current_w))

        if current_h > frame_h:
            current_h = frame_h
            focus_y = 0
        else:
            focus_y = max(0, min(focus_y, frame_h - current_h))

        return focus_x, focus_y, current_w, current_h

    def _build_state(self) -> LensState:
        """Build immutable state snapshot for policy decisions."""
        raw_size = int(self.current_size) if self.current_size else self.config.focus_size
        crop_w = max(32, (raw_size // 32) * 32)

        return LensState(
            current_center_x=self.current_center_x or 0.0,
            current_center_y=self.current_center_y or 0.0,
            current_size=self.current_size or float(self.config.focus_size),
            target_center_x=self.target_center_x or 0.0,
            target_center_y=self.target_center_y or 0.0,
            target_size=self.target_size or float(self.config.focus_size),
            origin_center_x=self.origin_center_x or 0.0,
            origin_center_y=self.origin_center_y or 0.0,
            origin_size=self.origin_size,
            crop_w=crop_w,
            crop_h=crop_w,
        )

    def _analyze_edges(self, detections: sv.Detections, state: LensState) -> EdgeProximity:
        """Analyze detection proximity to crop edges."""
        current_w = state.crop_w
        current_h = state.crop_h
        thresh = self.edge_threshold

        near_left = any(box[0] < thresh for box in detections.xyxy)
        near_right = any(box[2] > (current_w - thresh) for box in detections.xyxy)
        near_top = any(box[1] < thresh for box in detections.xyxy)
        near_bottom = any(box[3] > (current_h - thresh) for box in detections.xyxy)

        return EdgeProximity(
            near_left=near_left,
            near_right=near_right,
            near_top=near_top,
            near_bottom=near_bottom,
        )

    def update(self, detections: sv.Detections) -> None:
        """
        Update target position and size based on detection feedback.

        Delegates to composable policies for shift, expansion, and return behavior.
        """
        step = self.shift_step
        state = self._build_state()

        if len(detections) == 0:
            # Delegate to return policy
            dx, dy, ds = self.return_policy.compute_return(state, step)
            if self.target_center_x is not None:
                self.target_center_x += dx
            if self.target_center_y is not None:
                self.target_center_y += dy
            if self.target_size is not None:
                self.target_size += ds
            return

        # Analyze edge proximity
        edges = self._analyze_edges(detections, state)

        if DEBUG_LENS:
            boxes_info = [(f"y1={box[1]:.0f}", f"y2={box[3]:.0f}") for box in detections.xyxy]
            print(
                f"[LENS] size={state.crop_w} thresh={self.edge_threshold} | "
                f"boxes={boxes_info} | "
                f"near: L={edges.near_left} R={edges.near_right} "
                f"T={edges.near_top} B={edges.near_bottom} | "
                f"tgt_x={self.target_center_x:.0f} tgt_y={self.target_center_y:.0f} "
                f"tgt_sz={self.target_size:.0f}"
            )

        # Delegate to shift policy
        dx, dy = self.shift_policy.compute_shift(state, edges, detections, step)

        # Delegate to expansion policy
        ds = self.expansion_policy.compute_expansion(state, edges, detections, step)

        # Apply deltas
        if self.target_center_x is not None:
            self.target_center_x += dx
        if self.target_center_y is not None:
            self.target_center_y += dy
        if self.target_size is not None:
            self.target_size += ds
