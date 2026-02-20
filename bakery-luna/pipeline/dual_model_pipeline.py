"""
Dual-model inference pipeline backed by SenseRuntime.

This module orchestrates video-frame processing through SenseRuntime and handles:
- Domain entity construction (DTO -> Segmentation/PoseEstimation)
- Optional crop info exposure from lens interceptors
- Performance metrics
"""

from __future__ import annotations

from uuid import uuid4
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import cv2
import numpy as np

from bakery_base.events import (
    EventHook,
    EventKind,
    EventPublisher,
    PipelineHookContext,
    PipelineManifest,
)
from bakery_base.detection import BoundingBox, Mask, Segmentation
from bakery.core.entities.frame import CropInfo, Frame
from bakery.core.entities.model_config import PipelineConfig
from bakery_base.detection import PoseEstimation, Skeleton
from bakery.pipeline.milestones import MilestoneMarker
from bakery.utils import FPSCounter, PerformanceMetrics

if TYPE_CHECKING:
    from bakery_sense import PerceptionEnvelope, SenseRuntime, StageResult


class DualModelPipeline:
    """Application-level orchestrator over SenseRuntime outputs."""

    @staticmethod
    def _as_inference_metadata(metadata: object):
        from bakery_runtime.core.types import InferenceMetadata

        if isinstance(metadata, InferenceMetadata):
            return metadata
        if (
            hasattr(metadata, "unscale_boxes")
            and hasattr(metadata, "unscale_keypoints")
            and hasattr(metadata, "input_shape")
        ):
            return metadata
        return InferenceMetadata.from_preprocess(metadata)

    def _has_lens_interceptor(self) -> bool:
        if self._sense is None:
            return False
        interceptors = getattr(self._sense, "interceptors", None)
        if not isinstance(interceptors, (list, tuple)):
            return False
        return any(getattr(interceptor, "name", None) == "lens" for interceptor in interceptors)

    @staticmethod
    def _unscale_masks_to_original(
        masks: np.ndarray,
        metadata: object,
    ) -> np.ndarray:
        inference_meta = DualModelPipeline._as_inference_metadata(metadata)
        masks_np = np.asarray(masks).astype(bool)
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

        unscaled: list[np.ndarray] = []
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
            unscaled.append(resized)

        return np.asarray(unscaled, dtype=bool)

    @property
    def preprocess_cache(self):
        """Expose runtime preprocess cache for backward compatibility."""
        if self._sense is None:
            return None
        runtime = getattr(self._sense, "_runtime", None)
        if runtime is None:
            return None
        return getattr(runtime, "_preprocess_cache", None)

    @classmethod
    def from_sense_runtime(
        cls,
        sense: "SenseRuntime",
        config: PipelineConfig,
        *,
        hooks: list[EventHook[PipelineHookContext]] | None = None,
        publisher: EventPublisher | None = None,
        manifest: PipelineManifest | None = None,
        run_id: str | None = None,
    ) -> "DualModelPipeline":
        """Create pipeline backed by SenseRuntime.

        The stream_id is taken from SenseRuntime. Each SenseRuntime is
        responsible for one stream, so the pipeline inherits this identity.
        """
        instance = object.__new__(cls)
        instance.config = config
        instance.filter_policy = None
        instance._sense = sense
        instance._inference = None
        instance.seg_engine = None
        instance.pose_engine = None
        instance.metrics = PerformanceMetrics()
        instance.fps_counter = FPSCounter()
        instance.lens = None
        instance.focus_lens_config = None
        instance._cached_segmentation = None
        instance._current_crop_info = None
        instance._stop_requested = False
        instance._stop_emitted = False

        # Use stream_id from SenseRuntime when it is a non-empty string.
        stream_id_candidate = getattr(sense, "stream_id", None)
        stream_id = (
            stream_id_candidate
            if isinstance(stream_id_candidate, str) and stream_id_candidate.strip()
            else "default"
        )
        instance._marker = MilestoneMarker(
            run_id=run_id or str(uuid4()),
            hooks=hooks,
            publisher=publisher,
            manifest=manifest,
            camera_id=stream_id,
        )
        instance._marker.mark(
            EventKind.PIPELINE_STARTED,
            {
                "seg_interval": int(config.seg_interval),
                "filter_keypoints": bool(config.filter_keypoints),
                "stream_id": stream_id,
            },
        )
        return instance

    def process_frame(
        self,
        frame: Frame,
    ) -> Tuple[Segmentation, PoseEstimation]:
        """Process a single frame via SenseRuntime."""
        if self._sense is None:
            raise RuntimeError(
                "DualModelPipeline must be created via "
                "DualModelPipeline.from_sense_runtime(...)."
            )
        if self._stop_requested:
            return self._process_stop_boundary(frame.frame_id)
        return self._process_via_sense(frame)

    def _process_via_sense(
        self,
        frame: Frame,
    ) -> Tuple[Segmentation, PoseEstimation]:
        self.metrics.total_frames += 1
        self.fps_counter.tick()
        self._current_crop_info = None

        frame_context = self._marker.mark(
            EventKind.FRAME_ACCEPTED,
            {
                "input_shape": list(frame.data.shape),
            },
            frame_id=frame.frame_id,
        )
        # NOTE: hints are no longer passed per-frame to sense().
        # If needed, consider using RuntimeParams or interceptors.
        # For now, frame-level hook overrides are handled via frame_context.

        # Call sense with simplified API (stream_id known at construction)
        envelope = self._sense.sense(frame.data, frame.frame_id)
        frame_context = self._marker.mark(
            EventKind.SENSE_COMPLETED,
            {
                "latency_ms": float(envelope.total_latency_ms),
                "stages_executed": int(envelope.stages_executed),
                "stages_cached": int(envelope.stages_cached),
            },
            frame_id=frame.frame_id,
        )
        self._current_crop_info = self._sense_crop_info()

        for stage in envelope.stages.values():
            if not stage.is_fresh:
                continue
            role = stage.role.lower()
            if "seg" in role:
                self.metrics.seg_runs += 1
            elif "pose" in role:
                self.metrics.pose_runs += 1

        segmentation = self._build_segmentation_from_envelope(envelope, frame)
        pose_estimation = self._build_pose_from_envelope(envelope, frame)
        if frame_context.skip_pose_this_frame:
            pose_estimation = PoseEstimation.empty(frame.frame_id)

        self._marker.mark(
            EventKind.ENTITIES_BUILT,
            {
                "seg_count": len(segmentation),
                "pose_count": len(pose_estimation),
                "skip_pose_this_frame": frame_context.skip_pose_this_frame,
            },
            frame_id=frame.frame_id,
        )

        self._cached_segmentation = segmentation
        self._marker.mark(
            EventKind.FRAME_EMITTED,
            {
                "total_latency_ms": float(envelope.total_latency_ms),
            },
            frame_id=frame.frame_id,
        )
        self._marker.reset_frame_context()
        return segmentation, pose_estimation

    def _process_stop_boundary(self, frame_id: int) -> Tuple[Segmentation, PoseEstimation]:
        """Stop gracefully at frame boundary without invoking runtime inference."""
        if not self._stop_emitted:
            self._marker.mark(
                EventKind.PIPELINE_STOPPED,
                {
                    "frames_processed": int(self.metrics.total_frames),
                },
                frame_id=frame_id,
            )
            self._stop_emitted = True

        segmentation = self._cached_segmentation or Segmentation.empty(frame_id)
        pose = PoseEstimation.empty(frame_id)
        self._marker.reset_frame_context()
        return segmentation, pose

    def request_stop(self, reason: str = "user_requested") -> None:
        """Request graceful stop at next frame boundary."""
        self._stop_requested = True
        self._marker.mark(
            EventKind.PIPELINE_STOP_REQUESTED,
            {"reason": reason},
        )

    def finalize_stop(self, frame_id: int | None = None) -> None:
        """Emit stop-complete milestone when stop was requested out of band."""
        if self._stop_requested and not self._stop_emitted:
            self._marker.mark(
                EventKind.PIPELINE_STOPPED,
                {
                    "frames_processed": int(self.metrics.total_frames),
                },
                frame_id=frame_id,
            )
            self._stop_emitted = True
        self._marker.reset_frame_context()

    def _sense_crop_info(self) -> Optional[CropInfo]:
        if self._sense is None:
            return None

        interceptors = getattr(self._sense, "interceptors", None)
        if not isinstance(interceptors, (list, tuple)):
            return None

        for interceptor in interceptors:
            crop_info = getattr(interceptor, "current_crop_info", None)
            if crop_info is None:
                continue
            if isinstance(crop_info, CropInfo):
                return crop_info

            try:
                return CropInfo(
                    x=int(crop_info.x),
                    y=int(crop_info.y),
                    width=int(crop_info.width),
                    height=int(crop_info.height),
                    scale_factor=float(getattr(crop_info, "scale_factor", 1.0)),
                    pad_x=int(getattr(crop_info, "pad_x", 0)),
                    pad_y=int(getattr(crop_info, "pad_y", 0)),
                )
            except (AttributeError, TypeError, ValueError):
                return None

        return None

    def _find_stage_result(
        self,
        envelope: "PerceptionEnvelope",
        preferred_names: Sequence[str],
        role_markers: Sequence[str],
    ) -> "StageResult | None":
        for name in preferred_names:
            if name in envelope.stages:
                return envelope.stages[name]

        for stage in envelope.stages.values():
            role = stage.role.lower()
            if any(marker in role for marker in role_markers):
                return stage
        return None

    def _build_segmentation_from_envelope(
        self,
        envelope: "PerceptionEnvelope",
        frame: Frame,
    ) -> Segmentation:
        stage = self._find_stage_result(
            envelope,
            preferred_names=("seg", "segmentation"),
            role_markers=("seg", "mask"),
        )
        if stage is None:
            return Segmentation.empty(frame.frame_id)

        output = stage.output
        boxes = np.asarray(getattr(output, "boxes", np.empty((0, 4))), dtype=np.float32)
        if boxes.size == 0 or boxes.ndim != 2 or boxes.shape[1] != 4:
            return Segmentation.empty(stage.source_frame_id)

        metadata = getattr(stage, "metadata", None)
        has_lens_interceptor = self._has_lens_interceptor()
        if metadata is not None and not has_lens_interceptor:
            inference_meta = self._as_inference_metadata(metadata)
            boxes = inference_meta.unscale_boxes(boxes)

        scores = np.asarray(
            getattr(output, "scores", np.ones((boxes.shape[0],), dtype=np.float32)),
            dtype=np.float32,
        )
        class_ids = np.asarray(
            getattr(output, "class_ids", np.zeros((boxes.shape[0],), dtype=np.int64)),
            dtype=np.int64,
        )
        polygon_masks_raw = getattr(output, "polygon_masks", None)

        # Preferred path: consume polygon masks directly when available.
        if polygon_masks_raw is not None:
            polygons = tuple(polygon_masks_raw)
            frame_shape = (frame.height, frame.width)
            if metadata is not None:
                inference_meta = self._as_inference_metadata(metadata)
                polygons = inference_meta.unscale_polygons(polygons)
                frame_shape = (int(inference_meta.orig_h), int(inference_meta.orig_w))

            bbox_objects: list[BoundingBox] = []
            mask_objects: list[Mask] = []
            from bakery_runtime.core.mask_types import PolygonMask

            for index in range(boxes.shape[0]):
                confidence = (
                    float(np.clip(scores[index], 0.0, 1.0))
                    if index < len(scores)
                    else 0.0
                )
                class_id = int(class_ids[index]) if index < len(class_ids) else 0
                bbox = BoundingBox.from_xyxy(boxes[index], confidence, class_id)
                bbox_objects.append(bbox)

                polygon = polygons[index] if index < len(polygons) else None
                if polygon is None:
                    polygon = PolygonMask.empty(frame_shape)
                mask_objects.append(Mask.from_polygon(polygon, bbox, frame_shape))

            return Segmentation(
                bboxes=bbox_objects,
                masks=mask_objects,
                frame_id=stage.source_frame_id,
            )

        masks_raw = getattr(output, "masks", None)
        masks: np.ndarray | None = None
        if masks_raw is not None:
            masks = np.asarray(masks_raw).astype(np.bool_)
            if masks.ndim != 3:
                masks = None
            elif metadata is not None and not has_lens_interceptor:
                masks = self._unscale_masks_to_original(masks, metadata)

        bbox_objects: list[BoundingBox] = []
        mask_objects: list[Mask] = []
        from bakery_runtime.core.mask_types import PolygonMask

        for index in range(boxes.shape[0]):
            confidence = (
                float(np.clip(scores[index], 0.0, 1.0)) if index < len(scores) else 0.0
            )
            class_id = int(class_ids[index]) if index < len(class_ids) else 0
            bbox = BoundingBox.from_xyxy(boxes[index], confidence, class_id)
            bbox_objects.append(bbox)

            if masks is not None and index < masks.shape[0]:
                mask_data = masks[index]
                if mask_data.shape != (frame.height, frame.width):
                    mask_data = cv2.resize(
                        mask_data.astype(np.uint8),
                        (frame.width, frame.height),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(np.bool_)
                mask_objects.append(Mask.from_raster(mask_data, bbox))
            else:
                empty_polygon = PolygonMask.empty((frame.height, frame.width))
                mask_objects.append(
                    Mask.from_polygon(
                        empty_polygon,
                        bbox,
                        frame_shape=(frame.height, frame.width),
                    )
                )

        return Segmentation(
            bboxes=bbox_objects,
            masks=mask_objects,
            frame_id=stage.source_frame_id,
        )

    def _build_pose_from_envelope(
        self,
        envelope: "PerceptionEnvelope",
        frame: Frame,
    ) -> PoseEstimation:
        stage = self._find_stage_result(
            envelope,
            preferred_names=("pose", "pose_estimation"),
            role_markers=("pose", "keypoint"),
        )
        if stage is None:
            return PoseEstimation.empty(frame.frame_id)

        output = stage.output
        boxes = np.asarray(getattr(output, "boxes", np.empty((0, 4))), dtype=np.float32)
        keypoints = np.asarray(
            getattr(output, "keypoints", np.empty((0, 17, 3))), dtype=np.float32
        )
        metadata = getattr(stage, "metadata", None)
        if metadata is not None and not self._has_lens_interceptor():
            inference_meta = self._as_inference_metadata(metadata)
            if boxes.size > 0 and boxes.ndim == 2 and boxes.shape[1] == 4:
                boxes = inference_meta.unscale_boxes(boxes)
            if keypoints.size > 0 and keypoints.ndim == 3 and keypoints.shape[2] >= 3:
                keypoints = inference_meta.unscale_keypoints(keypoints)

        scores = np.asarray(
            getattr(output, "scores", np.ones((boxes.shape[0],), dtype=np.float32)),
            dtype=np.float32,
        )

        if boxes.size == 0 or boxes.ndim != 2 or boxes.shape[1] != 4:
            return PoseEstimation.empty(stage.source_frame_id)
        if keypoints.ndim != 3 or keypoints.shape[2] < 3:
            return PoseEstimation.empty(stage.source_frame_id)

        count = min(boxes.shape[0], keypoints.shape[0])
        if count == 0:
            return PoseEstimation.empty(stage.source_frame_id)

        skeletons: list[Skeleton] = []
        for index in range(count):
            if keypoints.shape[1] != 17:
                continue
            bbox = BoundingBox.from_xyxy(
                boxes[index],
                float(np.clip(scores[index], 0.0, 1.0)) if index < len(scores) else 0.0,
                class_id=0,
            )
            skeleton = Skeleton(
                keypoints=keypoints[index, :, :3].astype(np.float32),
                bbox=bbox,
            )
            skeletons.append(skeleton)

        if not skeletons:
            return PoseEstimation.empty(stage.source_frame_id)

        return PoseEstimation(
            skeletons=skeletons,
            frame_id=stage.source_frame_id,
        )

    def get_metrics(self) -> PerformanceMetrics:
        return self.metrics

    def reset_metrics(self):
        self.metrics = PerformanceMetrics()
        self.fps_counter.reset()
        if self._sense is not None:
            self._sense.reset()
        self._cached_segmentation = None
        self._current_crop_info = None
        self._stop_requested = False
        self._stop_emitted = False
        self._marker.reset_frame_context()

    def get_crop_info(self) -> Optional[CropInfo]:
        return self._current_crop_info
