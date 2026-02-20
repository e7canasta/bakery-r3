"""
bakery_runtime.geometry — Spatial types and coordinate transforms.

This package owns:
- PolygonMask — compact polygon-based mask representation
- LazyMaskArray — on-demand rasterization wrapper
- polygons_to_lazy_array — factory function
"""

from bakery_runtime.geometry.mask_types import (
    PolygonMask,
    LazyMaskArray,
    polygons_to_lazy_array,
)

__all__ = [
    "PolygonMask",
    "LazyMaskArray",
    "polygons_to_lazy_array",
]
