"""
Bakery Lens - Crop-based Inference Optimization.
"""

from typing import Optional, Protocol

import cv2
import numpy as np
import supervision as sv

from ._types import CropInfo, LensResult
from .config import FocusLensConfig
from .ops.crop import apply_focus_lens
from .ops.mapping import (
    crop_info_to_tuple,
    map_detections_to_full_frame,
    map_keypoints_to_full_frame,
    map_polygon_masks_to_full_frame,
)
from .policies import (
    BoundingBoxCoveragePolicy,
    CentroidTrackPolicy,
    EdgePressureExpansionPolicy,
    EdgeShiftPolicy,
    ExpansionPolicy,
    NoExpansionPolicy,
    NoReturnPolicy,
    NoShiftPolicy,
    ReturnPolicy,
    ReturnToCenterPolicy,
    ReturnToOriginPolicy,
    ShiftPolicy,
)
from .strategies import AdaptiveShiftLensStrategy, LensStrategy, StaticLensStrategy


class Lens(Protocol):
    """
    Public lens protocol.
    """
    
    def process(self, frame: np.ndarray, frame_id: int) -> LensResult:
        """Apply lens to frame. Returns cropped frame + metadata."""
        ...

    def map_detections(self, detections: sv.Detections, crop_info: CropInfo, frame_w: int, frame_h: int) -> sv.Detections:
        """Map detections from crop-space to full-frame-space."""
        ...
    
    def map_keypoints(self, keypoints: sv.KeyPoints, crop_info: CropInfo) -> sv.KeyPoints:
        """Map keypoints from crop-space to full-frame-space."""
        ...

    def update(self, detections: sv.Detections) -> None:
        """Feed detection results back for adaptive strategies."""
        ...


class BaseLens:
    """
    Base implementation of Lens protocol.
    Delegates positioning to a Strategy and cropping/mapping to Ops.
    """
    
    def __init__(self, config: FocusLensConfig, strategy: LensStrategy):
        self.config = config
        self.strategy = strategy
        
    def process(self, frame: np.ndarray, frame_id: int) -> LensResult:
        # 1. Handle frame sizing (Zoom/Pad) - currently coupled in apply_focus_lens
        # Ideally we refactor ops/crop.py to accept (x, y) from strategy.
        #
        # Let's override the config passed to apply_focus_lens with dynamic coords
        # computed by the strategy.
        
        # Calculate effective dimensions (after potential zoom/pad)
        # This duplicates logic from apply_focus_lens slightly but necessary for strategy
        frame_h, frame_w = frame.shape[:2]
        focus_size = self.config.focus_size
        eff_w, eff_h = frame_w, frame_h
        
        if frame_w < focus_size or frame_h < focus_size:
            if self.config.strategy == "zoom":
                scale = focus_size / min(frame_w, frame_h)
                eff_w = int(frame_w * scale)
                eff_h = int(frame_h * scale)
            elif self.config.strategy == "pad":
                # With pad, dimensions become at least focus_size
                eff_w = max(frame_w, focus_size)
                eff_h = max(frame_h, focus_size)
        
        # 2. Ask strategy for crop parameters
        # Strategy returns (x, y, w, h). Currently we assume square crops (w=h)
        # because FocusLensConfig uses a single 'focus_size'.
        crop_x, crop_y, crop_w, crop_h = self.strategy.compute_crop_params(eff_w, eff_h)
        
        # 3. Create a temporary config override with the computed position and size
        # We need to pass the adaptive size to the lower-level op.
        dynamic_config = FocusLensConfig(
            focus_size=crop_w,  # Use computed width as size
            focus_x=crop_x,
            focus_y=crop_y,
            strategy=self.config.strategy,
            adaptive=self.config.adaptive,
            edge_threshold=self.config.edge_threshold,
            shift_step=self.config.shift_step,
            smoothing=self.config.smoothing,
            allow_expand=self.config.allow_expand
        )
        
        # 4. Apply crop
        cropped_data, crop_info = apply_focus_lens(frame, frame_id, dynamic_config)
        
        return LensResult(
            frame=cropped_data,
            crop_info=crop_info,
            frame_id=frame_id
        )

    def map_detections(self, detections: sv.Detections, crop_info: CropInfo, frame_w: int, frame_h: int) -> sv.Detections:
        return map_detections_to_full_frame(detections, crop_info, frame_w, frame_h)

    def map_keypoints(self, keypoints: sv.KeyPoints, crop_info: CropInfo) -> sv.KeyPoints:
        return map_keypoints_to_full_frame(keypoints, crop_info)

    def update(self, detections: sv.Detections) -> None:
        self.strategy.update(detections)


def create_lens(
    config: FocusLensConfig,
    shift_policy: Optional[ShiftPolicy] = None,
    expansion_policy: Optional[ExpansionPolicy] = None,
    return_policy: Optional[ReturnPolicy] = None,
) -> Lens:
    """
    Factory to create a Lens instance.

    Args:
        config: Lens configuration
        shift_policy: Custom shift policy (only used when adaptive=True)
        expansion_policy: Custom expansion policy (only used when adaptive=True)
        return_policy: Custom return policy (only used when adaptive=True)

    Returns:
        Configured Lens instance

    Example:
        # Default behavior
        lens = create_lens(FocusLensConfig(focus_size=640, adaptive=True))

        # Custom policies
        lens = create_lens(
            FocusLensConfig(focus_size=640, adaptive=True),
            shift_policy=CentroidTrackPolicy(deadzone=0.15),
            expansion_policy=BoundingBoxCoveragePolicy(margin=0.2),
            return_policy=ReturnToOriginPolicy(),
        )
    """
    if config.adaptive:
        strategy = AdaptiveShiftLensStrategy(
            config,
            shift_policy=shift_policy,
            expansion_policy=expansion_policy,
            return_policy=return_policy,
        )
    else:
        strategy = StaticLensStrategy(config)

    return BaseLens(config, strategy)


__all__ = [
    # Core types
    "FocusLensConfig",
    "CropInfo",
    "LensResult",
    "Lens",
    "create_lens",
    # Policy protocols
    "ShiftPolicy",
    "ExpansionPolicy",
    "ReturnPolicy",
    # Shift policies
    "EdgeShiftPolicy",
    "CentroidTrackPolicy",
    "NoShiftPolicy",
    # Expansion policies
    "EdgePressureExpansionPolicy",
    "BoundingBoxCoveragePolicy",
    "NoExpansionPolicy",
    # Return policies
    "ReturnToOriginPolicy",
    "ReturnToCenterPolicy",
    "NoReturnPolicy",
    # Re-export pure ops for backwards compatibility / low-level usage
    "apply_focus_lens",
    "map_detections_to_full_frame",
    "map_keypoints_to_full_frame",
    "map_polygon_masks_to_full_frame",
    "crop_info_to_tuple",
]
