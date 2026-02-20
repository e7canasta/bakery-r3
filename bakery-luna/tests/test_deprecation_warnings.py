"""Tests for removed legacy constructors in DualModelPipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import warnings

import pytest

from bakery.core.entities.model_config import (
    Device,
    ModelConfig,
    ModelType,
    PipelineConfig,
    Precision,
)
from bakery.pipeline import DualModelPipeline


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


class TestLegacyConstructionRemoved:
    def test_direct_constructor_is_not_supported(self) -> None:
        seg_engine = MagicMock()
        pose_engine = MagicMock()

        with pytest.raises(TypeError, match="takes no arguments"):
            DualModelPipeline(
                seg_engine=seg_engine,
                pose_engine=pose_engine,
                config=_build_config(),
            )

    def test_from_inference_factory_is_removed(self) -> None:
        assert not hasattr(DualModelPipeline, "from_inference")

    def test_from_sense_runtime_does_not_emit_warning(self) -> None:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            DualModelPipeline.from_sense_runtime(MagicMock(), _build_config())

        deprecations = [
            item for item in captured if issubclass(item.category, DeprecationWarning)
        ]
        assert len(deprecations) == 0
