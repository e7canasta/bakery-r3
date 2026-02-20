"""
Detection entities - represents object detection results.

Domain entities for bounding boxes, masks, and segmentation aggregates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Tuple, Optional
import numpy as np

if TYPE_CHECKING:
    from bakery_runtime.core.mask_types import PolygonMask


_COCO_KP_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shld", "r_shld", "l_elb", "r_elb", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]


@dataclass
class BoundingBox:
    """
    Represents a bounding box detection.

    Attributes:
        x1: Top-left X coordinate
        y1: Top-left Y coordinate
        x2: Bottom-right X coordinate
        y2: Bottom-right Y coordinate
        confidence: Detection confidence score [0, 1]
        class_id: Class identifier (e.g., 0 for person in COCO)
    """

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int

    def __post_init__(self):
        """Validate bounding box."""
        if self.x2 < self.x1:
            raise ValueError(f"x2 must be >= x1, got x1={self.x1}, x2={self.x2}")
        if self.y2 < self.y1:
            raise ValueError(f"y2 must be >= y1, got y1={self.y1}, y2={self.y2}")
        if not 0 <= self.confidence <= 1:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")
        if self.class_id < 0:
            raise ValueError(f"Class ID must be non-negative, got {self.class_id}")

    @property
    def width(self) -> float:
        """Get bounding box width."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Get bounding box height."""
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """Get bounding box area."""
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        """Get bounding box center (x, y)."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def xyxy(self) -> np.ndarray:
        """Get bounding box as numpy array [x1, y1, x2, y2]."""
        return np.array([self.x1, self.y1, self.x2, self.y2])

    @classmethod
    def from_xyxy(cls, xyxy: np.ndarray, confidence: float, class_id: int) -> "BoundingBox":
        """
        Create BoundingBox from [x1, y1, x2, y2] array.

        Args:
            xyxy: Array [x1, y1, x2, y2]
            confidence: Detection confidence
            class_id: Class identifier

        Returns:
            BoundingBox instance
        """
        return cls(
            x1=float(xyxy[0]),
            y1=float(xyxy[1]),
            x2=float(xyxy[2]),
            y2=float(xyxy[3]),
            confidence=confidence,
            class_id=class_id,
        )

    def contains_point(self, x: float, y: float) -> bool:
        """
        Check if point (x, y) is inside bounding box.

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            True if point is inside box
        """
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def to_dict(self) -> dict:
        return {
            "x1": float(self.x1),
            "y1": float(self.y1),
            "x2": float(self.x2),
            "y2": float(self.y2),
            "width": float(self.width),
            "height": float(self.height),
            "confidence": float(self.confidence),
            "class_id": int(self.class_id),
        }


@dataclass
class Mask:
    """
    Segmentation mask stored as polygon with lazy rasterization.

    The mask is stored internally as a PolygonMask (compact representation).
    Rasterization to a boolean array happens on-demand when accessing `.data`.

    This design keeps Segmentation entities lightweight for APIs and events,
    while still providing full raster access when needed (e.g., for rendering).

    Attributes:
        polygon: PolygonMask with contours in target coordinate space
        bbox: Bounding box associated with this mask
        frame_shape: Target (H, W) for rasterization
    """

    polygon: "PolygonMask"
    bbox: BoundingBox
    frame_shape: Tuple[int, int]
    _cached_data: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def data(self) -> np.ndarray:
        """
        Get rasterized mask [H, W] as boolean array.

        Rasterization is lazy - computed on first access and cached.
        """
        if self._cached_data is None:
            raster = self.polygon.to_raster(self.frame_shape)
            # Use object.__setattr__ since dataclass might be frozen-ish
            object.__setattr__(self, "_cached_data", raster)
        return self._cached_data

    @property
    def shape(self) -> Tuple[int, int]:
        """Get mask shape (height, width)."""
        return self.frame_shape

    @property
    def area(self) -> int:
        """Get mask area (number of True pixels)."""
        return int(np.sum(self.data))

    def contains_point(self, x: int, y: int) -> bool:
        """
        Check if point (x, y) is inside mask.

        Args:
            x: X coordinate (integer)
            y: Y coordinate (integer)

        Returns:
            True if point is inside mask (mask[y, x] == True)
        """
        h, w = self.shape
        if 0 <= x < w and 0 <= y < h:
            return bool(self.data[y, x])
        return False

    def to_dict(self) -> dict:
        """Serialize mask metadata (not the full raster)."""
        h, w = self.shape
        return {
            "shape": [h, w],
            "num_contours": len(self.polygon.contours),
            "num_points": self.polygon.num_points,
            "bbox": self.bbox.to_dict(),
        }

    @classmethod
    def from_polygon(
        cls,
        polygon: "PolygonMask",
        bbox: BoundingBox,
        frame_shape: Tuple[int, int],
    ) -> "Mask":
        """Create Mask from polygon representation."""
        return cls(polygon=polygon, bbox=bbox, frame_shape=frame_shape)

    @classmethod
    def from_raster(
        cls,
        data: np.ndarray,
        bbox: BoundingBox,
    ) -> "Mask":
        """
        Create Mask from raster array (backwards compatibility).

        Converts raster to polygon internally.
        """
        from bakery_runtime.core.mask_types import PolygonMask

        if data.dtype != np.bool_:
            data = data.astype(bool)

        polygon = PolygonMask.from_raster(
            (data > 0).astype(np.uint8) if data.dtype == bool else data,
            bbox.xyxy,
            epsilon=2.0,
        )
        mask = cls(polygon=polygon, bbox=bbox, frame_shape=data.shape[:2])
        # Pre-cache the data since we already have it
        object.__setattr__(mask, "_cached_data", data.astype(bool))
        return mask


@dataclass
class Segmentation:
    """
    Aggregate of segmentation detection results.

    Represents all detections in a single frame including bounding boxes
    and corresponding masks.

    Attributes:
        bboxes: List of bounding boxes
        masks: List of masks (one per bbox)
        frame_id: Frame identifier this segmentation belongs to
    """

    bboxes: List[BoundingBox]
    masks: List[Mask]
    frame_id: int

    def __post_init__(self):
        """Validate segmentation."""
        if len(self.bboxes) != len(self.masks):
            raise ValueError(
                f"Number of bboxes ({len(self.bboxes)}) must match number of masks ({len(self.masks)})"
            )

    def __len__(self) -> int:
        """Get number of detections."""
        return len(self.bboxes)

    def filter_by_class(self, class_ids: List[int]) -> "Segmentation":
        """
        Filter segmentation by class IDs.

        Args:
            class_ids: List of class IDs to keep

        Returns:
            New Segmentation with only specified classes

        Example:
            >>> # Filter to keep only persons (class 0)
            >>> person_seg = segmentation.filter_by_class([0])
        """
        class_id_set = set(class_ids)
        filtered_bboxes = []
        filtered_masks = []

        for bbox, mask in zip(self.bboxes, self.masks):
            if bbox.class_id in class_id_set:
                filtered_bboxes.append(bbox)
                filtered_masks.append(mask)

        return Segmentation(
            bboxes=filtered_bboxes, masks=filtered_masks, frame_id=self.frame_id
        )

    def filter_by_confidence(self, min_confidence: float) -> "Segmentation":
        """
        Filter segmentation by minimum confidence.

        Args:
            min_confidence: Minimum confidence threshold

        Returns:
            New Segmentation with only detections above threshold
        """
        filtered_bboxes = []
        filtered_masks = []

        for bbox, mask in zip(self.bboxes, self.masks):
            if bbox.confidence >= min_confidence:
                filtered_bboxes.append(bbox)
                filtered_masks.append(mask)

        return Segmentation(
            bboxes=filtered_bboxes, masks=filtered_masks, frame_id=self.frame_id
        )

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "num_detections": len(self),
            "detections": [
                {"bbox": bbox.to_dict(), "mask": mask.to_dict()}
                for bbox, mask in zip(self.bboxes, self.masks)
            ],
        }

    @classmethod
    def empty(cls, frame_id: int) -> "Segmentation":
        """
        Create empty segmentation (no detections).

        Args:
            frame_id: Frame identifier

        Returns:
            Empty Segmentation
        """
        return cls(bboxes=[], masks=[], frame_id=frame_id)

    @classmethod
    def from_output(cls, output) -> "Segmentation":
        """
        Build a Segmentation entity from a SegmentationOutput DTO.

        Anti-corruption layer: transforms model-space coordinates
        to original image-space via InferenceMetadata and wraps
        arrays into domain objects.

        Supports both polygon-based masks (preferred, lightweight) and
        raster-based masks (legacy).

        Args:
            output: SegmentationOutput from bakery_runtime.core.types

        Returns:
            Segmentation entity with original image-space coordinates
        """
        if output.num_detections == 0:
            return cls.empty(output.frame_id)

        meta = output.metadata
        boxes = meta.unscale_boxes(output.boxes)
        frame_shape = (meta.orig_h, meta.orig_w)

        bbox_objects = []
        mask_objects = []

        # Prefer polygon masks if available (lightweight)
        if output.has_polygon_masks:
            # Transform polygons from MODEL_INPUT_SPACE to ORIGINAL_SPACE
            unscaled_polygons = meta.unscale_polygons(output.polygon_masks)

            for i in range(output.num_detections):
                bbox = BoundingBox.from_xyxy(
                    boxes[i], float(output.scores[i]), int(output.class_ids[i])
                )
                bbox_objects.append(bbox)

                polygon = unscaled_polygons[i] if i < len(unscaled_polygons) else None
                if polygon is not None:
                    mask_objects.append(
                        Mask.from_polygon(polygon, bbox, frame_shape)
                    )
                else:
                    # Empty mask fallback
                    from bakery_runtime.core.mask_types import PolygonMask
                    empty_poly = PolygonMask.empty(frame_shape)
                    mask_objects.append(
                        Mask.from_polygon(empty_poly, bbox, frame_shape)
                    )
        else:
            # Legacy path: process raster masks
            import cv2

            for i in range(output.num_detections):
                bbox = BoundingBox.from_xyxy(
                    boxes[i], float(output.scores[i]), int(output.class_ids[i])
                )
                bbox_objects.append(bbox)

                # Process mask: remove letterbox padding, resize, threshold
                masks = output.masks
                if masks is not None and hasattr(masks, 'size') and masks.size > 0 and i < len(masks):
                    mask = masks[i]
                    mask_h, mask_w = mask.shape
                    pad_top, pad_left = int(meta.pad_h), int(meta.pad_w)

                    # Crop mask to remove letterbox padding
                    mask_unpadded = mask[pad_top:mask_h - pad_top, pad_left:mask_w - pad_left]

                    # Resize to original frame dimensions
                    if mask_unpadded.shape[0] > 0 and mask_unpadded.shape[1] > 0:
                        mask_resized = cv2.resize(
                            mask_unpadded, (meta.orig_w, meta.orig_h),
                            interpolation=cv2.INTER_LINEAR,
                        )
                    else:
                        mask_resized = cv2.resize(
                            mask, (meta.orig_w, meta.orig_h),
                            interpolation=cv2.INTER_LINEAR,
                        )

                    mask_data = (mask_resized > 0.5).astype(np.bool_)
                else:
                    mask_data = np.zeros(frame_shape, dtype=np.bool_)

                mask_objects.append(Mask.from_raster(mask_data, bbox))

        return cls(bboxes=bbox_objects, masks=mask_objects, frame_id=output.frame_id)


    def __rich__(self):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        table = Table(
            box=None, padding=(0, 2), show_header=True, header_style="bold underline"
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("Box (xyxy)", style="cyan")
        table.add_column("W×H", style="blue")
        table.add_column("Conf", style="green")
        table.add_column("Cls", style="magenta")
        table.add_column("Mask px", style="yellow")

        for i, (bbox, mask) in enumerate(zip(self.bboxes, self.masks)):
            table.add_row(
                str(i),
                f"[{bbox.x1:.0f}, {bbox.y1:.0f}, {bbox.x2:.0f}, {bbox.y2:.0f}]",
                f"{bbox.width:.0f}×{bbox.height:.0f}",
                f"{bbox.confidence:.2f}",
                str(bbox.class_id),
                str(mask.area),
            )

        n = len(self)
        footer = Text.from_markup(
            f"[dim]{n} detection{'s' if n != 1 else ''}[/dim]"
            if n > 0 else "[dim]No detections[/dim]"
        )

        return Panel(
            Group(table, Text(""), footer),
            title=(
                f"[bold cyan]Segmentation[/bold cyan]"
                f" [dim]· frame {self.frame_id}[/dim]"
            ),
            border_style="cyan",
            expand=False,
        )

    def to_supervision(self):
        """
        Convert Segmentation to supervision Detections format.

        Returns:
            supervision.Detections object

        Example:
            >>> import supervision as sv
            >>> detections = segmentation.to_supervision()
        """
        import supervision as sv

        if len(self) == 0:
            return sv.Detections.empty()

        # Convert bboxes to xyxy array [N, 4]
        xyxy = np.array([bbox.xyxy for bbox in self.bboxes])

        # Extract confidence scores [N]
        confidence = np.array([bbox.confidence for bbox in self.bboxes])

        # Extract class IDs [N]
        class_id = np.array([bbox.class_id for bbox in self.bboxes])

        # Convert masks to boolean array [N, H, W]
        mask = np.array([mask.data for mask in self.masks])

        return sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            mask=mask
        )


@dataclass
class Skeleton:
    """
    Single person keypoints and associated bounding box.

    Attributes:
        keypoints: [17, 3] array (x, y, confidence) in frame space
        bbox: Bounding box associated with this person
    """

    keypoints: np.ndarray
    bbox: BoundingBox

    def __post_init__(self):
        if self.keypoints.ndim != 2 or self.keypoints.shape[1] != 3:
            raise ValueError(
                f"keypoints must be [K, 3] (x, y, conf), got {self.keypoints.shape}"
            )

    @property
    def num_keypoints(self) -> int:
        return self.keypoints.shape[0]

    @property
    def visible_keypoints(self) -> int:
        """Count keypoints with confidence > 0."""
        return int(np.sum(self.keypoints[:, 2] > 0))

    def to_dict(self) -> dict:
        n = self.num_keypoints
        names = _COCO_KP_NAMES if n == 17 else [str(i) for i in range(n)]
        return {
            "bbox": self.bbox.to_dict(),
            "visible_keypoints": self.visible_keypoints,
            "keypoints": [
                {
                    "name": names[i],
                    "x": float(kp[0]),
                    "y": float(kp[1]),
                    "confidence": float(kp[2]),
                }
                for i, kp in enumerate(self.keypoints)
            ],
        }


@dataclass
class PoseEstimation:
    """
    Aggregate of pose estimation results for one frame.

    Attributes:
        skeletons: List of Skeleton objects (one per detected person)
        frame_id: Frame identifier
    """

    skeletons: List[Skeleton]
    frame_id: int

    def __len__(self) -> int:
        return len(self.skeletons)

    @classmethod
    def empty(cls, frame_id: int) -> "PoseEstimation":
        """Create empty PoseEstimation (no detections)."""
        return cls(skeletons=[], frame_id=frame_id)

    @classmethod
    def from_output(cls, output) -> "PoseEstimation":
        """
        Build PoseEstimation from PoseOutput DTO.

        Anti-corruption layer: transforms model-space coordinates
        to original image-space via InferenceMetadata and wraps
        arrays into domain objects.

        Args:
            output: PoseOutput from bakery_runtime.core.types

        Returns:
            PoseEstimation entity with original image-space coordinates
        """
        if output.num_detections == 0:
            return cls.empty(output.frame_id)

        meta = output.metadata
        boxes = meta.unscale_boxes(output.boxes)        # [N, 4] frame space
        kps = meta.unscale_keypoints(output.keypoints)  # [N, 17, 3] frame space

        skeletons = []
        for i in range(output.num_detections):
            bbox = BoundingBox.from_xyxy(
                boxes[i], float(output.scores[i]), 0  # class 0 = person
            )
            skeletons.append(Skeleton(keypoints=kps[i], bbox=bbox))

        return cls(skeletons=skeletons, frame_id=output.frame_id)

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "num_skeletons": len(self),
            "skeletons": [s.to_dict() for s in self.skeletons],
        }

    def __rich__(self):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        table = Table(
            box=None, padding=(0, 2), show_header=True, header_style="bold underline"
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("Box (xyxy)", style="cyan")
        table.add_column("Conf", style="green")
        table.add_column("KP vis/tot", style="yellow")
        table.add_column("Top joints", style="blue")

        for i, skel in enumerate(self.skeletons):
            bbox = skel.bbox
            kp_conf = skel.keypoints[:, 2]
            total = skel.num_keypoints
            names = _COCO_KP_NAMES if total == 17 else [str(j) for j in range(total)]
            top_idx = kp_conf.argsort()[::-1][:4]
            top_names = ", ".join(
                names[j] for j in top_idx if kp_conf[j] > 0.5
            )

            table.add_row(
                str(i),
                f"[{bbox.x1:.0f}, {bbox.y1:.0f}, {bbox.x2:.0f}, {bbox.y2:.0f}]",
                f"{bbox.confidence:.2f}",
                f"{skel.visible_keypoints}/{total} vis",
                top_names,
            )

        n = len(self)
        footer = Text.from_markup(
            f"[dim]{n} skeleton{'s' if n != 1 else ''}[/dim]"
            if n > 0 else "[dim]No detections[/dim]"
        )

        return Panel(
            Group(table, Text(""), footer),
            title=(
                f"[bold magenta]PoseEstimation[/bold magenta]"
                f" [dim]· frame {self.frame_id}[/dim]"
            ),
            border_style="magenta",
            expand=False,
        )

    def to_supervision(self):
        """
        Convert PoseEstimation to supervision KeyPoints format.

        Returns:
            supervision.KeyPoints object

        Example:
            >>> import supervision as sv
            >>> keypoints = pose_estimation.to_supervision()
        """
        import supervision as sv

        if len(self) == 0:
            return sv.KeyPoints.empty()

        xy = np.array([s.keypoints[:, :2] for s in self.skeletons])    # [N, 17, 2]
        conf = np.array([s.keypoints[:, 2] for s in self.skeletons])   # [N, 17]

        return sv.KeyPoints(xy=xy, confidence=conf)
