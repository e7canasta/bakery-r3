"""
Composable policies for adaptive lens behavior.

Policies allow customization of:
- ShiftPolicy: How the crop window moves (edge-based, centroid-tracking, etc.)
- ExpansionPolicy: How the crop size changes (edge-pressure, bounding-box, etc.)
- ReturnPolicy: What happens when no detections (return-to-origin, stay put, etc.)
"""

from ._types import (
    EdgeProximity,
    ExpansionPolicy,
    LensState,
    ReturnPolicy,
    ShiftPolicy,
)
from .expansion import (
    BoundingBoxCoveragePolicy,
    EdgePressureExpansionPolicy,
    NoExpansionPolicy,
)
from .return_policy import (
    NoReturnPolicy,
    ReturnToCenterPolicy,
    ReturnToOriginPolicy,
)
from .shift import (
    CentroidTrackPolicy,
    EdgeShiftPolicy,
    NoShiftPolicy,
)

__all__ = [
    # Protocols
    "ShiftPolicy",
    "ExpansionPolicy",
    "ReturnPolicy",
    # Data types
    "LensState",
    "EdgeProximity",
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
]
