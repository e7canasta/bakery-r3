"""
Polygon-based mask representation for efficient memory usage.

This module provides compact mask representation as polygon contours,
with lazy rasterization on demand. This optimization reduces memory
usage from O(H×W) to O(P) where P << H×W, while maintaining full
compatibility with consumers expecting numpy arrays.

Key classes:
- PolygonMask: Immutable polygon representation of a single mask
- LazyMaskArray: Array-like wrapper that rasterizes on demand
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class PolygonMask:
    """Compact mask representation as polygon contours.

    Stores mask shape as simplified polygon contours extracted via
    cv2.findContours(). Coordinates are in the source coordinate space
    (typically MODEL_INPUT_SPACE).

    Attributes:
        contours: Tuple of contour arrays, each [N_points, 1, 2] as (x, y)
        bbox_xyxy: Bounding box [x1, y1, x2, y2] for spatial reference
        source_shape: (H, W) tuple of the original mask dimensions
    """

    contours: tuple[np.ndarray, ...]
    bbox_xyxy: np.ndarray
    source_shape: tuple[int, int]

    @classmethod
    def from_raster(
        cls,
        mask: np.ndarray,
        bbox: np.ndarray,
        epsilon: float = 2.0,
    ) -> PolygonMask:
        """Convert raster mask to polygon representation.

        Args:
            mask: 2D array with values in [0, 1] or boolean
            bbox: Bounding box [x1, y1, x2, y2] in same coordinate space
            epsilon: Polygon simplification tolerance (higher = fewer points)

        Returns:
            PolygonMask with extracted and simplified contours
        """
        # Binarize if needed
        if mask.dtype != np.uint8:
            binary = (mask > 0.5).astype(np.uint8)
        else:
            binary = mask

        # Find external contours only
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Simplify contours to reduce point count
        simplified = tuple(
            cv2.approxPolyDP(cnt.astype(np.float32), epsilon, closed=True)
            for cnt in contours
            if len(cnt) >= 3  # Need at least 3 points for a polygon
        )

        return cls(
            contours=simplified,
            bbox_xyxy=bbox.copy(),
            source_shape=mask.shape[:2],
        )

    @classmethod
    def empty(cls, shape: tuple[int, int]) -> PolygonMask:
        """Create an empty polygon mask."""
        return cls(
            contours=(),
            bbox_xyxy=np.array([0, 0, 0, 0], dtype=np.float32),
            source_shape=shape,
        )

    def to_raster(self, shape: tuple[int, int] | None = None) -> np.ndarray:
        """Rasterize polygon to boolean mask at target shape.

        Args:
            shape: Target (H, W). If None, uses source_shape.

        Returns:
            Boolean mask array [H, W]
        """
        if shape is None:
            shape = self.source_shape

        mask = np.zeros(shape, dtype=np.uint8)

        if not self.contours:
            return mask.astype(bool)

        # Scale contours if target shape differs from source
        if shape != self.source_shape:
            scale_y = shape[0] / self.source_shape[0]
            scale_x = shape[1] / self.source_shape[1]
            scaled_contours = [
                (cnt * np.array([[[scale_x, scale_y]]])).astype(np.int32)
                for cnt in self.contours
            ]
        else:
            scaled_contours = [cnt.astype(np.int32) for cnt in self.contours]

        # Fill polygons
        cv2.fillPoly(mask, scaled_contours, 1)

        return mask.astype(bool)

    def transform(
        self,
        ratio: float,
        pad_w: float,
        pad_h: float,
        clip_bounds: tuple[int, int] | None = None,
    ) -> PolygonMask:
        """Apply coordinate transformation to polygon points.

        This is the inverse letterbox transformation:
        new_coord = (old_coord - padding) / ratio

        Args:
            ratio: Scale ratio from letterbox preprocessing
            pad_w: Horizontal padding (each side)
            pad_h: Vertical padding (each side)
            clip_bounds: Optional (W, H) to clip coordinates

        Returns:
            New PolygonMask with transformed coordinates
        """
        if not self.contours:
            return PolygonMask(
                contours=(),
                bbox_xyxy=self.bbox_xyxy.copy(),
                source_shape=self.source_shape,
            )

        transformed_contours = []
        for contour in self.contours:
            pts = contour.astype(np.float32).copy()
            # Apply inverse letterbox: (coord - pad) / ratio
            pts[:, 0, 0] = (pts[:, 0, 0] - pad_w) / ratio  # x coords
            pts[:, 0, 1] = (pts[:, 0, 1] - pad_h) / ratio  # y coords

            # Clip to bounds if specified
            if clip_bounds is not None:
                pts[:, 0, 0] = np.clip(pts[:, 0, 0], 0, clip_bounds[0])
                pts[:, 0, 1] = np.clip(pts[:, 0, 1], 0, clip_bounds[1])

            transformed_contours.append(pts)

        # Transform bbox too
        bbox_transformed = self.bbox_xyxy.copy()
        bbox_transformed[[0, 2]] = (bbox_transformed[[0, 2]] - pad_w) / ratio
        bbox_transformed[[1, 3]] = (bbox_transformed[[1, 3]] - pad_h) / ratio

        if clip_bounds is not None:
            bbox_transformed[[0, 2]] = np.clip(bbox_transformed[[0, 2]], 0, clip_bounds[0])
            bbox_transformed[[1, 3]] = np.clip(bbox_transformed[[1, 3]], 0, clip_bounds[1])

        return PolygonMask(
            contours=tuple(transformed_contours),
            bbox_xyxy=bbox_transformed,
            source_shape=self.source_shape,
        )

    def offset(self, dx: float, dy: float) -> PolygonMask:
        """Apply offset to polygon coordinates.

        Args:
            dx: Horizontal offset
            dy: Vertical offset

        Returns:
            New PolygonMask with offset coordinates
        """
        if not self.contours:
            return PolygonMask(
                contours=(),
                bbox_xyxy=self.bbox_xyxy.copy(),
                source_shape=self.source_shape,
            )

        offset_contours = []
        for contour in self.contours:
            pts = contour.astype(np.float32).copy()
            pts[:, 0, 0] += dx
            pts[:, 0, 1] += dy
            offset_contours.append(pts)

        bbox_offset = self.bbox_xyxy.copy()
        bbox_offset[[0, 2]] += dx
        bbox_offset[[1, 3]] += dy

        return PolygonMask(
            contours=tuple(offset_contours),
            bbox_xyxy=bbox_offset,
            source_shape=self.source_shape,
        )

    def scale(self, scale_factor: float) -> PolygonMask:
        """Scale polygon coordinates.

        Args:
            scale_factor: Uniform scale factor

        Returns:
            New PolygonMask with scaled coordinates
        """
        if not self.contours or scale_factor == 1.0:
            return self

        scaled_contours = []
        for contour in self.contours:
            pts = contour.astype(np.float32).copy()
            pts *= scale_factor
            scaled_contours.append(pts)

        bbox_scaled = self.bbox_xyxy.copy() * scale_factor

        return PolygonMask(
            contours=tuple(scaled_contours),
            bbox_xyxy=bbox_scaled,
            source_shape=self.source_shape,
        )

    @property
    def num_points(self) -> int:
        """Total number of points across all contours."""
        return sum(len(cnt) for cnt in self.contours)

    @property
    def is_empty(self) -> bool:
        """True if no contours or all contours are degenerate."""
        return len(self.contours) == 0


@dataclass
class LazyMaskArray:
    """Array-like wrapper that rasterizes polygon masks on demand.

    Implements numpy array protocol so it can be used wherever
    numpy arrays are expected (e.g., supervision.Detections.mask).

    The rasterization is lazy:
    - Individual mask access via __getitem__ rasterizes only that mask
    - Full array access via __array__ rasterizes all and caches result
    - Iteration yields individual rasterized masks

    Attributes:
        polygons: Tuple of PolygonMask objects
        target_shape: (H, W) for rasterization output
    """

    polygons: tuple[PolygonMask, ...]
    target_shape: tuple[int, int]
    _cached_raster: np.ndarray | None = field(default=None, repr=False)

    def __array__(self, dtype: np.dtype | None = None) -> np.ndarray:
        """NumPy array protocol - rasterize all masks on access."""
        arr = self._get_or_compute_full_raster()
        if dtype is not None:
            return arr.astype(dtype)
        return arr

    def _get_or_compute_full_raster(self) -> np.ndarray:
        """Get cached raster or compute it."""
        if self._cached_raster is not None:
            return self._cached_raster

        if len(self.polygons) == 0:
            raster = np.empty((0, *self.target_shape), dtype=bool)
        else:
            masks = [poly.to_raster(self.target_shape) for poly in self.polygons]
            raster = np.array(masks, dtype=bool)

        # Cache for future access (mutable field in frozen-ish dataclass)
        object.__setattr__(self, "_cached_raster", raster)
        return raster

    def __len__(self) -> int:
        """Number of masks."""
        return len(self.polygons)

    def __getitem__(self, idx: int | slice) -> np.ndarray:
        """Index access - rasterize specific mask(s).

        For single index: returns [H, W] boolean array
        For slice: returns [N, H, W] boolean array
        """
        if self._cached_raster is not None:
            return self._cached_raster[idx]

        if isinstance(idx, slice):
            # Slice access - rasterize range
            polys = self.polygons[idx]
            return np.array(
                [p.to_raster(self.target_shape) for p in polys],
                dtype=bool,
            )

        # Single index - rasterize just that mask
        return self.polygons[idx].to_raster(self.target_shape)

    def __iter__(self) -> Iterator[np.ndarray]:
        """Iterate with lazy per-mask rasterization."""
        if self._cached_raster is not None:
            yield from self._cached_raster
        else:
            for poly in self.polygons:
                yield poly.to_raster(self.target_shape)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape as (N, H, W)."""
        return (len(self.polygons), *self.target_shape)

    @property
    def ndim(self) -> int:
        """Number of dimensions (always 3)."""
        return 3

    @property
    def dtype(self) -> np.dtype:
        """Data type (always bool)."""
        return np.dtype(bool)

    @property
    def size(self) -> int:
        """Total number of elements."""
        n, h, w = self.shape
        return n * h * w

    def is_rasterized(self) -> bool:
        """Check if full raster has been computed and cached."""
        return self._cached_raster is not None

    def invalidate_cache(self) -> None:
        """Clear cached raster (e.g., if polygons were modified)."""
        object.__setattr__(self, "_cached_raster", None)


def polygons_to_lazy_array(
    polygons: Sequence[PolygonMask],
    target_shape: tuple[int, int],
) -> LazyMaskArray:
    """Create LazyMaskArray from sequence of polygons.

    Args:
        polygons: Sequence of PolygonMask objects
        target_shape: (H, W) for rasterization

    Returns:
        LazyMaskArray wrapping the polygons
    """
    return LazyMaskArray(
        polygons=tuple(polygons),
        target_shape=target_shape,
    )
