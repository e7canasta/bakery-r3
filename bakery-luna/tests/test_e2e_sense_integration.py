"""End-to-end integration tests for Sense + Luna pipeline path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from bakery.core.entities.frame import Frame
from bakery.core.entities.model_config import (
    Device,
    ModelConfig,
    ModelType,
    PipelineConfig,
    Precision,
)
from bakery.pipeline import DualModelPipeline
from bakery_lens import (
    CropInfo,
    LensResult,
    map_detections_to_full_frame,
    map_keypoints_to_full_frame,
)
from bakery_runtime.core.nmodel_inference import NModelInference
from bakery_runtime.core.scheduled_model import ScheduledModel
from bakery_runtime.core.scheduling import AlwaysRun
from bakery_runtime.core.stages import ScheduledStage
from bakery_sense import (
    ModelInstance,
    RuntimeParams,
    SenseManifest,
    SenseRuntime,
    StageRole,
    StageSpec,
)
from bakery_sense.interceptors import SenseLensStageInterceptor


@dataclass(frozen=True)
class _SegDecoded:
    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: np.ndarray | None = None


class _FixedDecodedBackend:
    """Minimal backend returning deterministic decoded outputs."""

    def __init__(
        self,
        output_factory,
        input_shape: tuple[int, int] = (640, 640),
    ) -> None:
        self._output_factory = output_factory
        self._input_shape = input_shape

    def get_input_shape(self) -> tuple[int, int]:
        return self._input_shape

    def infer_tensor(self, tensor: np.ndarray) -> dict[str, np.ndarray]:
        del tensor
        return {"output0": np.zeros((1, 1, 1), dtype=np.float32)}

    def postprocess(self, raw_outputs: dict[str, np.ndarray], metadata: object) -> _SegDecoded:
        del raw_outputs, metadata
        return self._output_factory()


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


@pytest.fixture
def mock_lens() -> MagicMock:
    lens = MagicMock()
    lens._update_calls = []
    lens._process_count = 0

    def process_side_effect(frame: np.ndarray, frame_id: int) -> LensResult:
        lens._process_count += 1
        crop_info = CropInfo(x=200, y=100, width=640, height=640)
        cropped = frame[
            crop_info.y : crop_info.y + crop_info.height,
            crop_info.x : crop_info.x + crop_info.width,
        ].copy()
        return LensResult(frame=cropped, crop_info=crop_info, frame_id=frame_id)

    def update_side_effect(detections: object) -> None:
        boxes = getattr(detections, "xyxy", None)
        if boxes is not None:
            lens._update_calls.append(np.asarray(boxes).copy())

    lens.process.side_effect = process_side_effect
    lens.update.side_effect = update_side_effect
    lens.map_detections.side_effect = (
        lambda detections, crop_info, frame_w, frame_h: map_detections_to_full_frame(
            detections, crop_info, frame_w, frame_h
        )
    )
    lens.map_keypoints.side_effect = (
        lambda keypoints, crop_info: map_keypoints_to_full_frame(keypoints, crop_info)
    )
    return lens


def _build_sense_pipeline(mock_lens: MagicMock) -> DualModelPipeline:
    backend = _FixedDecodedBackend(
        output_factory=lambda: _SegDecoded(
            boxes=np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32),
            scores=np.array([0.95], dtype=np.float32),
            class_ids=np.array([0], dtype=np.int64),
            masks=None,
        )
    )
    stage = ScheduledStage(
        name="seg",
        role="segmentation",
        model=ScheduledModel(backend, AlwaysRun()),
    )

    manifest = SenseManifest.simple(
        manifest_id="e2e-sense",
        stages=[
            StageSpec(
                name="seg",
                role=StageRole.SEGMENTATION,
                model_path="/tmp/seg.xml",
                input_shape=(640, 640),
            ),
        ],
    )

    runtime = NModelInference(stages=[stage])
    runtime.add_interceptor(SenseLensStageInterceptor(mock_lens))

    sense = SenseRuntime(
        runtime=runtime,
        manifest=manifest,
        params=RuntimeParams(gop_size=1000),
    )
    return DualModelPipeline.from_sense_runtime(sense, _build_config())


class TestEndToEndSenseIntegration:
    def test_full_pipeline_with_sense(self, mock_lens: MagicMock) -> None:
        pipeline = _build_sense_pipeline(mock_lens)

        frame = Frame.from_array(np.zeros((1080, 1920, 3), dtype=np.uint8), frame_id=0)
        seg, pose = pipeline.process_frame(frame)

        assert mock_lens._process_count == 1
        assert len(seg) == 1
        assert len(pose) == 0

        bbox = seg.bboxes[0]
        np.testing.assert_allclose([bbox.x1, bbox.y1, bbox.x2, bbox.y2], [300, 200, 400, 300])

    def test_lens_receives_crop_space_coordinates(self, mock_lens: MagicMock) -> None:
        pipeline = _build_sense_pipeline(mock_lens)

        frame = Frame.from_array(np.zeros((1080, 1920, 3), dtype=np.uint8), frame_id=0)
        pipeline.process_frame(frame)

        assert len(mock_lens._update_calls) == 1
        np.testing.assert_allclose(
            mock_lens._update_calls[0],
            np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32),
        )

    def test_multiple_frames_maintain_state(self, mock_lens: MagicMock) -> None:
        pipeline = _build_sense_pipeline(mock_lens)

        for frame_id in range(5):
            frame = Frame.from_array(
                np.zeros((1080, 1920, 3), dtype=np.uint8),
                frame_id=frame_id,
            )
            pipeline.process_frame(frame)

        assert mock_lens._process_count == 5
        assert len(mock_lens._update_calls) == 5

    def test_bridge_factory_pipeline_constructs(self) -> None:
        seg = MagicMock(spec=ModelInstance)
        pose = MagicMock(spec=ModelInstance)
        seg.info.model_path = Path("/tmp/seg.xml")
        pose.info.model_path = Path("/tmp/pose.xml")
        seg.get_input_shape.return_value = (640, 640)
        pose.get_input_shape.return_value = (640, 640)

        sense = SenseRuntime.from_dual_models(seg, pose)
        pipeline = DualModelPipeline.from_sense_runtime(sense, _build_config())

        assert pipeline._sense is sense
        assert pipeline._inference is None
