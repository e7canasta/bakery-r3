"""Pose entities – re-export from bakery_base (canonical)."""
from bakery_base.detection import Skeleton, PoseEstimation, _COCO_KP_NAMES

COCO_KEYPOINT_NAMES = _COCO_KP_NAMES

# KeyPoint no longer exists — Skeleton uses ndarray [K, 3] directly.
# Providing a compat stub so __init__.py import doesn't break:
KeyPoint = None  # DEPRECATED — remove after updating __init__.py

__all__ = ["Skeleton", "PoseEstimation", "COCO_KEYPOINT_NAMES", "KeyPoint"]
