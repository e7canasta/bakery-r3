"""
SenseLensStageInterceptor - adapter wrapping bakery-lens as StageInterceptor.

This interceptor:
1. pre_stage: applies lens crop and returns CropInfo metadata
2. post_stage: updates lens with CROP_SPACE detections, then maps output to
   ORIGINAL_SPACE coordinates
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, is_dataclass, replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
import supervision as sv

if TYPE_CHECKING:
    from bakery_lens import CropInfo, Lens
    from bakery_runtime.core.interceptors import InterceptorContext
    from bakery_runtime.core.types import StageOutput


@dataclass(frozen=True)
class LensInterceptorConfig:
    """Configuration for SenseLensStageInterceptor."""

    apply_to_stages: frozenset[str] | None = None
    min_scene_stability: float = 0.0
    stability_context_key: str = "scene_stability"

    def __post_init__(self) -> None:
        if self.apply_to_stages is not None and not isinstance(
            self.apply_to_stages,
            frozenset,
        ):
            object.__setattr__(
                self,
                "apply_to_stages",
                frozenset(self.apply_to_stages),
            )


class SenseLensStageInterceptor:
    """
    StageInterceptor that wraps bakery-lens.

    Coordinate flow:
    - pre_stage: ORIGINAL_SPACE -> CROP_SPACE
    - post_stage: CROP_SPACE -> ORIGINAL_SPACE

    Cache invalidation:
    When the crop position changes significantly (adaptive lens), cached
    segmentation results would be incorrectly positioned. This interceptor
    tracks crop changes and signals via context when cache should be invalidated.
    """

    # Minimum pixel movement to trigger cache invalidation
    CROP_CHANGE_THRESHOLD = 5

    def __init__(
        self,
        lens: "Lens",
        config: LensInterceptorConfig | None = None,
    ) -> None:
        self._lens = lens
        self._config = config or LensInterceptorConfig()
        self._current_crop_info: "CropInfo | None" = None
        self._previous_crop_info: "CropInfo | None" = None

    @property
    def name(self) -> str:
        return "lens"

    def should_intercept(self, stage_name: str) -> bool:
        if self._config.apply_to_stages is None:
            return True
        return stage_name in self._config.apply_to_stages

    def _crop_changed_significantly(
        self,
        old: "CropInfo | None",
        new: "CropInfo | None",
    ) -> bool:
        """Check if crop position changed enough to invalidate cached results."""
        if old is None or new is None:
            return old is not new
        dx = abs(new.x - old.x)
        dy = abs(new.y - old.y)
        dw = abs(new.width - old.width)
        dh = abs(new.height - old.height)
        return (
            dx > self.CROP_CHANGE_THRESHOLD
            or dy > self.CROP_CHANGE_THRESHOLD
            or dw > self.CROP_CHANGE_THRESHOLD
            or dh > self.CROP_CHANGE_THRESHOLD
        )

    def pre_stage(
        self,
        frame: np.ndarray,
        stage_name: str,
        context: "InterceptorContext",
    ) -> tuple[np.ndarray, "CropInfo | None"]:
        del stage_name

        self._current_crop_info = None

        if self._config.min_scene_stability > 0.0:
            stability = context.get(self._config.stability_context_key, 1.0)
            try:
                stability_value = float(stability)
            except (TypeError, ValueError):
                stability_value = 1.0
            if stability_value < self._config.min_scene_stability:
                return frame, None

        result = self._lens.process(frame, context.frame_id)
        self._current_crop_info = result.crop_info

        # Signal cache invalidation if crop moved significantly
        if self._crop_changed_significantly(self._previous_crop_info, result.crop_info):
            context.set("lens:crop_changed", True)

        self._previous_crop_info = result.crop_info
        return result.frame, result.crop_info

    def post_stage(
        self,
        output: "StageOutput[Any]",
        stage_name: str,
        crop_info: "CropInfo | None",
        context: "InterceptorContext",
    ) -> "StageOutput[Any]":
        if crop_info is None:
            return output

        # Skip coordinate mapping for cached outputs. Cached outputs were already
        # transformed to full-frame space on their original frame. Re-applying
        # the mapping with the current frame's crop_info causes a visual "sweep"
        # artifact because the mask shifts by the delta between crop positions.
        from bakery_runtime.core.types import Freshness

        if output.freshness == Freshness.CACHED:
            return output

        stage_metadata = context.get(f"preprocess:{stage_name}")
        detections = self._extract_detections(output.value)
        detections = self._to_crop_space_detections(detections, stage_metadata)
        if detections is not None:
            # Critical: update receives CROP_SPACE coordinates.
            self._lens.update(detections)

        mapped_value = self._map_to_original_space(
            value=output.value,
            stage_name=stage_name,
            crop_info=crop_info,
            context=context,
            detections=detections,
            stage_metadata=stage_metadata,
        )

        from bakery_runtime.core.types import StageOutput

        return StageOutput(
            value=mapped_value,
            source_frame_id=output.source_frame_id,
            freshness=output.freshness,
            produced_at=output.produced_at,
        )

    def _extract_detections(self, value: Any) -> sv.Detections | None:
        if isinstance(value, sv.Detections):
            return value

        to_detections = getattr(value, "to_detections", None)
        if callable(to_detections):
            candidate = to_detections()
            if isinstance(candidate, sv.Detections):
                return candidate

        boxes = getattr(value, "boxes", None)
        if boxes is None:
            return None

        boxes_np = np.asarray(boxes, dtype=np.float32)
        if boxes_np.size == 0:
            return sv.Detections.empty()

        if boxes_np.ndim != 2 or boxes_np.shape[1] != 4:
            return None

        scores = getattr(value, "scores", None)
        class_ids = getattr(value, "class_ids", None)
        masks = getattr(value, "masks", None)
        polygon_masks = getattr(value, "polygon_masks", None)

        confidence_np = (
            None if scores is None else np.asarray(scores, dtype=np.float32)
        )
        class_ids_np = (
            None if class_ids is None else np.asarray(class_ids, dtype=np.int64)
        )
        masks_np = None
        if masks is not None and polygon_masks is None:
            # Threshold at 0.5 before converting to bool - masks are sigmoid outputs [0, 1]
            masks_np = (np.asarray(masks) > 0.5).astype(bool)

        return sv.Detections(
            xyxy=boxes_np,
            confidence=confidence_np,
            class_id=class_ids_np,
            mask=masks_np,
        )

    def _extract_keypoints(self, value: Any) -> np.ndarray | None:
        keypoints = getattr(value, "keypoints", None)
        if keypoints is None:
            return None
        keypoints_np = np.asarray(keypoints, dtype=np.float32)
        if keypoints_np.ndim != 3:
            return None
        if keypoints_np.shape[2] < 2:
            return None
        return keypoints_np

    def _map_to_original_space(
        self,
        value: Any,
        stage_name: str,
        crop_info: "CropInfo",
        context: "InterceptorContext",
        detections: sv.Detections | None,
        stage_metadata: object | None,
    ) -> Any:
        orig_h, orig_w = context.original_frame_shape[:2]

        mapped_boxes: np.ndarray | None = None
        mapped_scores: np.ndarray | None = None
        mapped_class_ids: np.ndarray | None = None
        mapped_masks: np.ndarray | None = None
        mapped_polygons: tuple[Any, ...] | None = None

        if detections is not None:
            mapped_detections = self._lens.map_detections(
                detections,
                crop_info,
                frame_w=orig_w,
                frame_h=orig_h,
            )
            mapped_boxes = mapped_detections.xyxy
            mapped_scores = mapped_detections.confidence
            mapped_class_ids = mapped_detections.class_id
            mapped_masks = mapped_detections.mask

        polygons = self._extract_polygon_masks(value)
        if polygons is not None:
            polygons_crop = self._to_crop_space_polygons(polygons, stage_metadata)
            mapped_polygons = self._map_polygons_to_original_space(
                polygons_crop,
                crop_info,
                frame_w=orig_w,
                frame_h=orig_h,
            )
            if mapped_masks is None:
                from bakery_runtime.core.mask_types import polygons_to_lazy_array

                mapped_masks = polygons_to_lazy_array(mapped_polygons, (orig_h, orig_w))

        mapped_keypoints = self._map_keypoints_if_present(
            value,
            crop_info,
            stage_name=stage_name,
            stage_metadata=stage_metadata,
        )

        if mapped_boxes is None and mapped_keypoints is None and mapped_polygons is None:
            return value

        return self._create_mapped_value(
            original=value,
            mapped_boxes=mapped_boxes,
            mapped_scores=mapped_scores,
            mapped_class_ids=mapped_class_ids,
            mapped_masks=mapped_masks,
            mapped_polygons=mapped_polygons,
            mapped_keypoints=mapped_keypoints,
        )

    def _map_keypoints_if_present(
        self,
        value: Any,
        crop_info: "CropInfo",
        stage_name: str,
        stage_metadata: object | None,
    ) -> np.ndarray | None:
        del stage_name
        keypoints_np = self._extract_keypoints(value)
        if keypoints_np is None:
            return None
        if keypoints_np.size == 0:
            return keypoints_np

        keypoints_np = self._to_crop_space_keypoints(keypoints_np, stage_metadata)
        if keypoints_np is None:
            return None

        xy = keypoints_np[:, :, :2].astype(np.float32)
        confidence = (
            keypoints_np[:, :, 2].astype(np.float32)
            if keypoints_np.shape[2] > 2
            else None
        )

        class_ids = getattr(value, "class_ids", None)
        class_ids_np = None
        if class_ids is not None:
            class_ids_np = np.asarray(class_ids, dtype=np.int64)
            if class_ids_np.ndim != 1 or class_ids_np.shape[0] != keypoints_np.shape[0]:
                class_ids_np = None

        keypoints = sv.KeyPoints(
            xy=xy,
            class_id=class_ids_np,
            confidence=confidence,
        )
        mapped_keypoints = self._lens.map_keypoints(keypoints, crop_info)
        mapped_xy = mapped_keypoints.xy.astype(np.float32)

        if keypoints_np.shape[2] > 2:
            original_confidence = keypoints_np[:, :, 2:3].astype(np.float32)
            return np.concatenate((mapped_xy, original_confidence), axis=2)

        return mapped_xy

    def _to_crop_space_detections(
        self,
        detections: sv.Detections | None,
        stage_metadata: object | None,
    ) -> sv.Detections | None:
        if detections is None:
            return None
        if stage_metadata is None:
            return detections

        from bakery_runtime.core.types import InferenceMetadata

        # Handle case where stage_metadata is already an InferenceMetadata
        if isinstance(stage_metadata, InferenceMetadata):
            inference_meta = stage_metadata
        else:
            try:
                inference_meta = InferenceMetadata.from_preprocess(stage_metadata)
            except Exception:
                return detections

        boxes = inference_meta.unscale_boxes(np.asarray(detections.xyxy, dtype=np.float32))
        masks = self._unscale_masks_to_crop_space(detections.mask, inference_meta)

        return sv.Detections(
            xyxy=boxes.astype(np.float32),
            confidence=detections.confidence,
            class_id=detections.class_id,
            mask=masks,
        )

    def _to_crop_space_keypoints(
        self,
        keypoints: np.ndarray,
        stage_metadata: object | None,
    ) -> np.ndarray | None:
        if stage_metadata is None:
            return keypoints
        if keypoints.ndim != 3 or keypoints.shape[2] < 2:
            return None

        from bakery_runtime.core.types import InferenceMetadata

        # Handle case where stage_metadata is already an InferenceMetadata
        if isinstance(stage_metadata, InferenceMetadata):
            inference_meta = stage_metadata
        else:
            try:
                inference_meta = InferenceMetadata.from_preprocess(stage_metadata)
            except Exception:
                return keypoints

        if keypoints.shape[2] >= 3:
            return inference_meta.unscale_keypoints(keypoints)

        # Keep API tolerant for unexpected [N, K, 2] payloads.
        augmented = np.concatenate(
            (
                keypoints,
                np.ones((*keypoints.shape[:2], 1), dtype=np.float32),
            ),
            axis=2,
        )
        unscaled = inference_meta.unscale_keypoints(augmented)
        return unscaled[:, :, :2]

    def _extract_polygon_masks(self, value: Any) -> tuple[Any, ...] | None:
        polygon_masks = getattr(value, "polygon_masks", None)
        if polygon_masks is None:
            return None
        try:
            return tuple(polygon_masks)
        except Exception:
            return None

    def _to_crop_space_polygons(
        self,
        polygons: tuple[Any, ...],
        stage_metadata: object | None,
    ) -> tuple[Any, ...]:
        if stage_metadata is None:
            return polygons

        from bakery_runtime.core.types import InferenceMetadata

        if isinstance(stage_metadata, InferenceMetadata):
            inference_meta = stage_metadata
        else:
            try:
                inference_meta = InferenceMetadata.from_preprocess(stage_metadata)
            except Exception:
                return polygons

        try:
            return inference_meta.unscale_polygons(polygons)
        except Exception:
            return polygons

    def _map_polygons_to_original_space(
        self,
        polygons: tuple[Any, ...],
        crop_info: "CropInfo",
        *,
        frame_w: int,
        frame_h: int,
    ) -> tuple[Any, ...]:
        from bakery_lens import map_polygon_masks_to_full_frame

        return map_polygon_masks_to_full_frame(
            polygons,
            crop_info,
            full_width=frame_w,
            full_height=frame_h,
        )

    def _unscale_masks_to_crop_space(
        self,
        masks: np.ndarray | None,
        inference_meta: Any,
    ) -> np.ndarray | None:
        if masks is None:
            return None

        # Threshold at 0.5 before converting to bool - masks are sigmoid outputs [0, 1]
        masks_np = (np.asarray(masks) > 0.5).astype(bool)
        if masks_np.size == 0:
            return masks_np

        input_h, input_w = map(int, inference_meta.input_shape)
        orig_w = int(inference_meta.orig_w)
        orig_h = int(inference_meta.orig_h)
        pad_w = float(inference_meta.pad_w)
        pad_h = float(inference_meta.pad_h)

        x1 = int(np.floor(pad_w))
        y1 = int(np.floor(pad_h))
        x2 = int(np.ceil(input_w - pad_w))
        y2 = int(np.ceil(input_h - pad_h))

        x1 = max(0, min(x1, input_w - 1))
        y1 = max(0, min(y1, input_h - 1))
        x2 = max(x1 + 1, min(x2, input_w))
        y2 = max(y1 + 1, min(y2, input_h))

        resized_masks: list[np.ndarray] = []
        for mask in masks_np:
            working = mask
            if working.shape != (input_h, input_w):
                working = cv2.resize(
                    working.astype(np.uint8),
                    (input_w, input_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            cropped = working[y1:y2, x1:x2]
            if cropped.size == 0:
                resized = np.zeros((orig_h, orig_w), dtype=bool)
            else:
                resized = cv2.resize(
                    cropped.astype(np.uint8),
                    (orig_w, orig_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            resized_masks.append(resized)

        return np.asarray(resized_masks, dtype=bool)

    def _create_mapped_value(
        self,
        original: Any,
        mapped_boxes: np.ndarray | None,
        mapped_scores: np.ndarray | None,
        mapped_class_ids: np.ndarray | None,
        mapped_masks: np.ndarray | None,
        mapped_polygons: tuple[Any, ...] | None,
        mapped_keypoints: np.ndarray | None,
    ) -> Any:
        field_names: set[str] = set()
        if is_dataclass(original) and not isinstance(original, type):
            field_names = set(getattr(original, "__dataclass_fields__", {}).keys())

        if field_names:
            updates: dict[str, Any] = {}
            if mapped_boxes is not None and "boxes" in field_names:
                updates["boxes"] = mapped_boxes
            if mapped_scores is not None and "scores" in field_names:
                updates["scores"] = mapped_scores
            if mapped_class_ids is not None and "class_ids" in field_names:
                updates["class_ids"] = mapped_class_ids
            if mapped_masks is not None and "masks" in field_names:
                updates["masks"] = mapped_masks
            if mapped_polygons is not None and "polygon_masks" in field_names:
                updates["polygon_masks"] = mapped_polygons
            elif mapped_masks is not None and "polygon_masks" in field_names:
                # After raster mapping through lens, polygon coordinates are stale.
                updates["polygon_masks"] = None
            if mapped_keypoints is not None and "keypoints" in field_names:
                updates["keypoints"] = mapped_keypoints
            if updates:
                return replace(original, **updates)
            return original

        try:
            copied = copy(original)
        except Exception:
            return original

        try:
            if mapped_boxes is not None and hasattr(copied, "boxes"):
                copied.boxes = mapped_boxes
            if mapped_scores is not None and hasattr(copied, "scores"):
                copied.scores = mapped_scores
            if mapped_class_ids is not None and hasattr(copied, "class_ids"):
                copied.class_ids = mapped_class_ids
            if mapped_masks is not None and hasattr(copied, "masks"):
                copied.masks = mapped_masks
            if mapped_polygons is not None and hasattr(copied, "polygon_masks"):
                copied.polygon_masks = mapped_polygons
            elif mapped_masks is not None and hasattr(copied, "polygon_masks"):
                copied.polygon_masks = None
            if mapped_keypoints is not None and hasattr(copied, "keypoints"):
                copied.keypoints = mapped_keypoints
            return copied
        except Exception:
            return original

    @property
    def lens(self) -> "Lens":
        """Underlying bakery-lens instance."""
        return self._lens

    @property
    def current_crop_info(self) -> "CropInfo | None":
        """Last crop metadata returned by pre_stage."""
        return self._current_crop_info
