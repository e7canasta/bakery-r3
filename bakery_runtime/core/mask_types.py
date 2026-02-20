"""
Backward-compatibility shim — canonical location: bakery_runtime.geometry.mask_types
"""
# ruff: noqa: F401
from bakery_runtime.geometry.mask_types import (
    PolygonMask,
    LazyMaskArray,
    polygons_to_lazy_array,
)

__all__ = ["PolygonMask", "LazyMaskArray", "polygons_to_lazy_array"]
