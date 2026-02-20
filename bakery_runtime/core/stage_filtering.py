"""
Internal stage-filter strategy registry for NModelInference.

Keeps role-specific filtering behavior out of the orchestration loop.
"""

from __future__ import annotations

from typing import Mapping, Protocol, TYPE_CHECKING

import numpy as np

from bakery_runtime.filtering import (
    filter_detections,
    filter_keypoints,
    filter_pose_detections,
)
from bakery_runtime.processing.postprocessors import SegmentationDecoded, PoseDecoded

if TYPE_CHECKING:
    from bakery_runtime.filtering.policy import FilterPolicy

DecodedOutput = SegmentationDecoded | PoseDecoded


class StageFilterStrategy(Protocol):
    """Strategy contract for role-based decoded-output filtering."""

    def apply(self, output: DecodedOutput, policy: "FilterPolicy") -> DecodedOutput:
        ...


class SegmentationStageFilter:
    """Filtering strategy for segmentation outputs."""

    @staticmethod
    def _compute_keep(
        scores: np.ndarray,
        class_ids: np.ndarray,
        policy: "FilterPolicy",
    ) -> np.ndarray:
        keep = np.ones(len(scores), dtype=bool)
        if policy.has_class_filter:
            keep &= np.isin(class_ids, policy.classes)
        thresholds = np.array(
            [policy.resolve_class_confidence(int(cls_id)) for cls_id in class_ids],
            dtype=np.float32,
        )
        keep &= scores >= thresholds
        return keep

    @staticmethod
    def _resolve_mask_shape(
        masks: object,
        polygons: tuple[object, ...],
    ) -> tuple[int, int]:
        shape = getattr(masks, "shape", None)
        if isinstance(shape, tuple) and len(shape) == 3:
            return (int(shape[1]), int(shape[2]))
        if polygons:
            source_shape = getattr(polygons[0], "source_shape", None)
            if isinstance(source_shape, tuple) and len(source_shape) == 2:
                return (int(source_shape[0]), int(source_shape[1]))
        return (0, 0)

    def apply(self, output: DecodedOutput, policy: "FilterPolicy") -> DecodedOutput:
        if not isinstance(output, SegmentationDecoded):
            raise TypeError("Segmentation stage must return SegmentationDecoded")

        if output.has_polygon_masks:
            keep = self._compute_keep(output.scores, output.class_ids, policy)
            boxes = output.boxes[keep]
            scores = output.scores[keep]
            class_ids = output.class_ids[keep]
            polygons = output.polygon_masks or ()
            filtered_polygons = tuple(
                polygon
                for index, polygon in enumerate(polygons)
                if index < len(keep) and bool(keep[index])
            )
            target_shape = self._resolve_mask_shape(output.masks, filtered_polygons)
            from bakery_runtime.geometry.mask_types import polygons_to_lazy_array

            masks = polygons_to_lazy_array(filtered_polygons, target_shape)
            return SegmentationDecoded(
                boxes=boxes,
                scores=scores,
                class_ids=class_ids,
                masks=masks,
                polygon_masks=filtered_polygons,
            )

        boxes, scores, class_ids, masks = filter_detections(
            output.boxes,
            output.scores,
            output.class_ids,
            output.masks,
            policy,
        )
        return SegmentationDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            masks=masks,
            polygon_masks=None,
        )


class PoseStageFilter:
    """Filtering strategy for pose outputs."""

    def apply(self, output: DecodedOutput, policy: "FilterPolicy") -> DecodedOutput:
        if not isinstance(output, PoseDecoded):
            raise TypeError("Pose stage must return PoseDecoded")
        keypoints, boxes, scores = filter_pose_detections(
            output.keypoints,
            output.boxes,
            output.scores,
            policy,
        )
        if len(keypoints) > 0 and policy.has_keypoint_filter:
            keypoints, boxes, scores = filter_keypoints(
                keypoints,
                boxes,
                scores,
                policy,
            )
        return PoseDecoded(
            boxes=boxes,
            scores=scores,
            class_ids=np.zeros(len(boxes), dtype=np.int64),
            keypoints=keypoints,
        )


class StageFilterRegistry:
    """Resolver from stage role to filtering strategy."""

    __slots__ = ("_by_role",)

    def __init__(
        self,
        by_role: Mapping[str, StageFilterStrategy] | None = None,
    ) -> None:
        self._by_role = dict(by_role or {})

    def resolve(self, role: str) -> StageFilterStrategy | None:
        return self._by_role.get(role)


def default_stage_filter_registry() -> StageFilterRegistry:
    return StageFilterRegistry(
        by_role={
            "segmentation": SegmentationStageFilter(),
            "pose": PoseStageFilter(),
        }
    )
