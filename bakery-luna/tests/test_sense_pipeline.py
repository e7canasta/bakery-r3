"""Tests for DualModelPipeline with SenseRuntime."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from bakery.core.entities.frame import CropInfo, Frame
from bakery.core.entities.model_config import (
    Device,
    ModelConfig,
    ModelType,
    PipelineConfig,
    Precision,
)
from bakery.pipeline import DualModelPipeline
from bakery_sense import InferenceType, PerceptionEnvelope, StageResult
from bakery_base.events import (
    EventEnvelope,
    EventHook,
    EventKind,
    PipelineHookContext,
)


@dataclass(frozen=True)
class _SegOutput:
    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: np.ndarray | None = None


@dataclass(frozen=True)
class _PoseOutput:
    boxes: np.ndarray
    scores: np.ndarray
    keypoints: np.ndarray


class _Metadata:
    """Minimal metadata fixture matching InferenceMetadata.from_preprocess contract."""

    ratio = 0.5
    pad_w = 0.0
    pad_h = 40.0
    orig_w = 640
    orig_h = 480
    input_shape = (320, 320)

    def __getitem__(self, key: str):
        return getattr(self, key)


def _build_config() -> PipelineConfig:
    seg = ModelConfig(
        model_path=Path("/tmp/seg.xml"),
        model_type=ModelType.SEGMENTATION,
        resolution=640,
        device=Device.CPU,
        precision=Precision.FP32,
        confidence=0.25,
    )
    pose = ModelConfig(
        model_path=Path("/tmp/pose.xml"),
        model_type=ModelType.POSE,
        resolution=640,
        device=Device.CPU,
        precision=Precision.FP32,
        confidence=0.25,
    )
    return PipelineConfig(segmentation=seg, pose=pose, seg_interval=5)


def _make_envelope(frame_id: int, include_pose: bool = True) -> PerceptionEnvelope:
    seg_output = _SegOutput(
        boxes=np.array([[100.0, 120.0, 220.0, 260.0]], dtype=np.float32),
        scores=np.array([0.9], dtype=np.float32),
        class_ids=np.array([0], dtype=np.int64),
        masks=np.ones((1, 480, 640), dtype=bool),
    )
    stages = {
        "seg": StageResult(
            name="seg",
            role="segmentation",
            output=seg_output,
            inference_type=InferenceType.FULL,
            latency_ms=10.0,
            source_frame_id=frame_id,
        )
    }
    if include_pose:
        pose_output = _PoseOutput(
            boxes=np.array([[100.0, 120.0, 220.0, 260.0]], dtype=np.float32),
            scores=np.array([0.95], dtype=np.float32),
            keypoints=np.zeros((1, 17, 3), dtype=np.float32),
        )
        stages["pose"] = StageResult(
            name="pose",
            role="pose",
            output=pose_output,
            inference_type=InferenceType.FULL,
            latency_ms=12.0,
            source_frame_id=frame_id,
        )

    return PerceptionEnvelope(
        stream_id="default",
        frame_id=frame_id,
        timestamp=datetime.now(),
        stages=stages,
        inference_type=InferenceType.FULL,
        max_cache_age_frames=0,
        scene_stability=1.0,
        total_latency_ms=22.0,
        stages_executed=len(stages),
        stages_cached=0,
        manifest_id="test",
        manifest_version="1.0",
    )


class TestDualModelPipelineWithSense:
    def test_from_sense_runtime_factory(self) -> None:
        mock_sense = MagicMock()
        mock_sense.stream_id = "test-stream"
        pipeline = DualModelPipeline.from_sense_runtime(mock_sense, _build_config())

        assert pipeline._sense is mock_sense
        assert pipeline._inference is None
        assert pipeline.lens is None

    def test_process_frame_delegates_to_sense(self) -> None:
        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=True,
        )
        pipeline = DualModelPipeline.from_sense_runtime(mock_sense, _build_config())

        frame = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=7)
        seg, pose = pipeline.process_frame(frame)

        mock_sense.sense.assert_called_once()
        assert len(seg) == 1
        assert len(pose) == 1
        assert seg.frame_id == 7
        assert pose.frame_id == 7

    def test_process_frame_handles_missing_pose_stage(self) -> None:
        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=False,
        )
        pipeline = DualModelPipeline.from_sense_runtime(mock_sense, _build_config())

        frame = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=3)
        seg, pose = pipeline.process_frame(frame)

        assert len(seg) == 1
        assert len(pose) == 0

    def test_process_frame_exposes_crop_info_from_interceptor(self) -> None:
        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=True,
        )

        mock_interceptor = MagicMock()
        mock_interceptor.current_crop_info = CropInfo(
            x=10,
            y=20,
            width=320,
            height=320,
        )
        mock_sense.interceptors = [mock_interceptor]

        pipeline = DualModelPipeline.from_sense_runtime(mock_sense, _build_config())
        frame = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=11)

        pipeline.process_frame(frame)
        crop_info = pipeline.get_crop_info()

        assert crop_info is not None
        assert crop_info.x == 10
        assert crop_info.y == 20
        assert crop_info.width == 320
        assert crop_info.height == 320

    def test_process_frame_unscales_model_input_outputs_without_lens(self) -> None:
        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        metadata = _Metadata()

        seg_output = _SegOutput(
            boxes=np.array([[80.0, 80.0, 160.0, 160.0]], dtype=np.float32),
            scores=np.array([0.9], dtype=np.float32),
            class_ids=np.array([0], dtype=np.int64),
            masks=np.ones((1, 320, 320), dtype=bool),
        )
        pose_output = _PoseOutput(
            boxes=np.array([[80.0, 80.0, 160.0, 160.0]], dtype=np.float32),
            scores=np.array([0.95], dtype=np.float32),
            keypoints=np.zeros((1, 17, 3), dtype=np.float32),
        )
        pose_output.keypoints[0, 0] = np.array([100.0, 100.0, 0.9], dtype=np.float32)

        stages = {
            "seg": StageResult(
                name="seg",
                role="segmentation",
                output=seg_output,
                inference_type=InferenceType.FULL,
                latency_ms=10.0,
                source_frame_id=5,
                metadata=metadata,
            ),
            "pose": StageResult(
                name="pose",
                role="pose",
                output=pose_output,
                inference_type=InferenceType.FULL,
                latency_ms=12.0,
                source_frame_id=5,
                metadata=metadata,
            ),
        }
        mock_sense.sense.return_value = PerceptionEnvelope(
            stream_id="default",
            frame_id=5,
            timestamp=datetime.now(),
            stages=stages,
            inference_type=InferenceType.FULL,
            max_cache_age_frames=0,
            scene_stability=1.0,
            total_latency_ms=22.0,
            stages_executed=2,
            stages_cached=0,
            manifest_id="test",
            manifest_version="1.0",
        )
        mock_sense.interceptors = []

        pipeline = DualModelPipeline.from_sense_runtime(mock_sense, _build_config())
        frame = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=5)
        seg, pose = pipeline.process_frame(frame)

        assert len(seg) == 1
        bbox = seg.bboxes[0]
        np.testing.assert_allclose(
            [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
            [160.0, 80.0, 320.0, 240.0],
            atol=1e-3,
        )
        assert len(pose) == 1
        np.testing.assert_allclose(
            np.array(
                [
                    pose.skeletons[0].keypoints[0, 0],
                    pose.skeletons[0].keypoints[0, 1],
                ],
                dtype=np.float32,
            ),
            np.array([200.0, 120.0], dtype=np.float32),
            atol=1e-3,
        )

    def test_pipeline_emits_milestones_with_custom_publisher(self) -> None:
        class _Publisher:
            def __init__(self) -> None:
                self.events: list[EventEnvelope] = []

            def publish(self, envelope: EventEnvelope) -> None:
                self.events.append(envelope)

            def subscribe(self, subscriber) -> None:
                del subscriber

            def unsubscribe(self, subscriber) -> None:
                del subscriber

        publisher = _Publisher()
        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=True,
        )
        pipeline = DualModelPipeline.from_sense_runtime(
            mock_sense,
            _build_config(),
            publisher=publisher,
            run_id="run-test",
        )

        frame = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=9)
        pipeline.process_frame(frame)

        kinds = [event.header.kind for event in publisher.events]
        assert EventKind.PIPELINE_STARTED in kinds
        assert EventKind.FRAME_ACCEPTED in kinds
        assert EventKind.SENSE_COMPLETED in kinds
        assert EventKind.ENTITIES_BUILT in kinds
        assert EventKind.FRAME_EMITTED in kinds

    def test_hook_can_skip_pose_this_frame(self) -> None:
        class _SkipPoseHook(EventHook[PipelineHookContext]):
            def on_event(
                self,
                envelope: EventEnvelope,
                context: PipelineHookContext,
            ) -> PipelineHookContext:
                if envelope.header.kind == EventKind.SENSE_COMPLETED:
                    return PipelineHookContext(
                        skip_pose_this_frame=True,
                        force_segmentation_this_frame=context.force_segmentation_this_frame,
                        confidence_override=context.confidence_override,
                        lens_action=context.lens_action,
                        audit_tags=context.audit_tags,
                        metadata=dict(context.metadata),
                    )
                return context

        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=True,
        )
        pipeline = DualModelPipeline.from_sense_runtime(
            mock_sense,
            _build_config(),
            hooks=[_SkipPoseHook()],
        )

        frame = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=2)
        seg, pose = pipeline.process_frame(frame)

        assert len(seg) == 1
        assert len(pose) == 0

    def test_request_stop_stops_at_next_frame_boundary(self) -> None:
        class _Publisher:
            def __init__(self) -> None:
                self.events: list[EventEnvelope] = []

            def publish(self, envelope: EventEnvelope) -> None:
                self.events.append(envelope)

            def subscribe(self, subscriber) -> None:
                del subscriber

            def unsubscribe(self, subscriber) -> None:
                del subscriber

        publisher = _Publisher()
        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=True,
        )
        pipeline = DualModelPipeline.from_sense_runtime(
            mock_sense,
            _build_config(),
            publisher=publisher,
        )

        frame0 = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=0)
        pipeline.process_frame(frame0)
        pipeline.request_stop(reason="unit-test")

        frame1 = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=1)
        seg, pose = pipeline.process_frame(frame1)

        assert mock_sense.sense.call_count == 1
        assert len(seg) == 1
        assert len(pose) == 0
        kinds = [event.header.kind for event in publisher.events]
        assert EventKind.PIPELINE_STOP_REQUESTED in kinds
        assert EventKind.PIPELINE_STOPPED in kinds

    def test_finalize_stop_emits_stopped_without_extra_frame(self) -> None:
        class _Publisher:
            def __init__(self) -> None:
                self.events: list[EventEnvelope] = []

            def publish(self, envelope: EventEnvelope) -> None:
                self.events.append(envelope)

            def subscribe(self, subscriber) -> None:
                del subscriber

            def unsubscribe(self, subscriber) -> None:
                del subscriber

        publisher = _Publisher()
        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=True,
        )
        pipeline = DualModelPipeline.from_sense_runtime(
            mock_sense,
            _build_config(),
            publisher=publisher,
        )

        frame0 = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=0)
        pipeline.process_frame(frame0)
        pipeline.request_stop(reason="finalize-test")
        pipeline.finalize_stop(frame_id=1)

        kinds = [event.header.kind for event in publisher.events]
        assert EventKind.PIPELINE_STOP_REQUESTED in kinds
        assert EventKind.PIPELINE_STOPPED in kinds

    def test_publish_failure_is_fail_open(self) -> None:
        class _FailingPublisher:
            def publish(self, envelope: EventEnvelope) -> None:
                del envelope
                raise RuntimeError("publisher down")

            def subscribe(self, subscriber) -> None:
                del subscriber

            def unsubscribe(self, subscriber) -> None:
                del subscriber

        mock_sense = MagicMock()
        mock_sense.stream_id = "default"
        mock_sense.sense.side_effect = lambda frame, frame_id: _make_envelope(
            frame_id=frame_id,
            include_pose=True,
        )
        pipeline = DualModelPipeline.from_sense_runtime(
            mock_sense,
            _build_config(),
            publisher=_FailingPublisher(),
        )

        frame = Frame.from_array(np.zeros((480, 640, 3), dtype=np.uint8), frame_id=5)
        seg, pose = pipeline.process_frame(frame)

        assert len(seg) == 1
        assert len(pose) == 1
