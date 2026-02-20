"""Tier 1 -> Tier 2 boundary DTOs (MODEL_INPUT_SPACE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from bakery_runtime.geometry.mask_types import PolygonMask


@dataclass(frozen=True)
class SegmentationDecoded:
    """Segmentation tensors in MODEL_INPUT_SPACE."""

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: Any
    polygon_masks: "tuple[PolygonMask, ...] | None" = None

    @property
    def has_polygon_masks(self) -> bool:
        """True when polygon representation is available."""
        return self.polygon_masks is not None


@dataclass(frozen=True)
class PoseDecoded:
    """Pose tensors in MODEL_INPUT_SPACE."""

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    keypoints: np.ndarray


__all__ = ["SegmentationDecoded", "PoseDecoded"]
