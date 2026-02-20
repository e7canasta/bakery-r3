"""
Integration Tests for ModelInstance with Pool backend.

Feature: Pool-backed ModelInstance
    Background: ModelInstance using shared pool slots instead of dedicated engine
"""

import pytest
from pathlib import Path
from threading import Thread, Barrier
from queue import Queue

import numpy as np
import openvino as ov
from openvino.runtime import opset10

from bakery_engine_pool import OpenVINOPool
from bakery_runtime_contracts import InferenceSlotUnavailable, model_id_from_info
from bakery_catalog.model_info import ModelInfo, ModelType, Precision


class TestModelInstanceFromPool:
    """
    Feature: ModelInstance.from_pool()
    Background: Create pool-backed model instances using catalog pattern
    """

    def test_from_pool_creates_working_instance(self, tmp_path, mock_model_info):
        """
        Scenario: Pool-backed instance runs inference
            Given a pool with a preloaded segmentation model
            When I create ModelInstance.from_pool()
            And run inference
            Then should return postprocessed results
        """
        from bakery_runtime import ModelInstance

        # Given
        model_path = _create_seg_test_model(tmp_path / "seg.xml")
        info = mock_model_info(model_path, ModelType.SEGMENTATION)

        pool = OpenVINOPool(device="CPU")
        pool.preload_from_info(info, n_slots=2)

        # When
        instance = ModelInstance.from_pool(pool, info, timeout_ms=100)

        # Then - instance should work
        assert instance.get_input_shape() == (640, 640)
        assert instance.active_device == "POOL"

        # Run inference
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = instance.infer_image(image)
        assert result is not None

        pool.shutdown()

    def test_from_pool_raises_on_slot_unavailable(self, tmp_path, mock_model_info):
        """
        Scenario: Inference fails when no slots available
            Given a pool with 1 slot that is held
            When another instance tries to infer
            Then should raise InferenceSlotUnavailable
        """
        from bakery_runtime import ModelInstance

        # Given
        model_path = _create_seg_test_model(tmp_path / "seg.xml")
        info = mock_model_info(model_path, ModelType.SEGMENTATION)
        model_id = model_id_from_info(info)

        pool = OpenVINOPool(device="CPU")
        pool.preload_from_info(info, n_slots=1)

        # Hold the only slot
        slot = pool.acquire(model_id, timeout_ms=100)

        instance = ModelInstance.from_pool(pool, info, timeout_ms=10)

        # When/Then
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        with pytest.raises(InferenceSlotUnavailable):
            instance.infer_image(image)

        slot.release()
        pool.shutdown()

    def test_multiple_instances_share_pool(self, tmp_path, mock_model_info):
        """
        Scenario: Multiple instances share the same pool
            Given a pool with 2 slots
            When I create 2 ModelInstance from the same pool
            Then both should work concurrently
        """
        from bakery_runtime import ModelInstance

        # Given
        model_path = _create_seg_test_model(tmp_path / "seg.xml")
        info = mock_model_info(model_path, ModelType.SEGMENTATION)

        pool = OpenVINOPool(device="CPU")
        pool.preload_from_info(info, n_slots=2)

        instance1 = ModelInstance.from_pool(pool, info)
        instance2 = ModelInstance.from_pool(pool, info)

        results = Queue()
        barrier = Barrier(2)

        def worker(instance, worker_id):
            barrier.wait()
            image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            try:
                result = instance.infer_image(image)
                results.put((worker_id, True, result))
            except Exception as e:
                results.put((worker_id, False, str(e)))

        # When
        t1 = Thread(target=worker, args=(instance1, 1))
        t2 = Thread(target=worker, args=(instance2, 2))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        # Then
        outcomes = []
        while not results.empty():
            outcomes.append(results.get())

        assert len(outcomes) == 2
        assert all(success for _, success, _ in outcomes)

        pool.shutdown()

    def test_pool_instance_and_direct_instance_can_coexist(
        self, tmp_path, mock_model_info
    ):
        """
        Scenario: Pool-backed and direct instances coexist
            Given both a pool-backed instance and a direct instance
            When both run inference
            Then both should succeed
        """
        from bakery_runtime import ModelInstance, Device

        # Given
        model_path = _create_seg_test_model(tmp_path / "seg.xml")
        info = mock_model_info(model_path, ModelType.SEGMENTATION)

        # Pool-backed instance
        pool = OpenVINOPool(device="CPU")
        pool.preload_from_info(info, n_slots=1)
        pool_instance = ModelInstance.from_pool(pool, info)

        # Direct instance
        direct_instance = ModelInstance.from_info(info, device=Device.CPU)

        # When
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        pool_result = pool_instance.infer_image(image)
        direct_result = direct_instance.infer_image(image)

        # Then - both should produce results
        assert pool_result is not None
        assert direct_result is not None
        # Active device differs
        assert pool_instance.active_device == "POOL"
        assert direct_instance.active_device in ("CPU", "GPU")

        pool.shutdown()


class TestPoolCatalogIntegration:
    """
    Feature: Pool + Catalog Integration
    Background: Use preload_from_info() and from_pool() with catalog ModelInfo
    """

    def test_preload_from_info_derives_model_id(self, tmp_path, mock_model_info):
        """
        Scenario: preload_from_info returns canonical model_id
            Given a ModelInfo
            When I call pool.preload_from_info()
            Then should return model_id as "{model_name}@{resolution}"
        """
        # Given
        model_path = _create_seg_test_model(tmp_path / "seg.xml")
        info = mock_model_info(model_path, ModelType.SEGMENTATION)

        pool = OpenVINOPool(device="CPU")

        # When
        model_id = pool.preload_from_info(info, n_slots=1)

        # Then
        assert model_id == f"{info.model_name}@{info.resolution}"
        assert model_id in pool.pool_status()

        pool.shutdown()

    def test_model_id_from_info_helper(self, tmp_path, mock_model_info):
        """
        Scenario: model_id_from_info derives correct key
            Given a ModelInfo with name and resolution
            When I call model_id_from_info()
            Then should return "{model_name}@{resolution}"
        """
        # Given
        model_path = _create_seg_test_model(tmp_path / "seg.xml")
        info = mock_model_info(model_path, ModelType.SEGMENTATION)

        # When
        model_id = model_id_from_info(info)

        # Then
        assert model_id == "test-seg@640"


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_model_info():
    """Factory for creating ModelInfo objects with catalog-compatible names."""

    def _create(model_path: Path, model_type: ModelType) -> ModelInfo:
        # Use realistic model names that follow convention
        name_map = {
            ModelType.SEGMENTATION: "test-seg",
            ModelType.POSE: "test-pose",
            ModelType.DETECTION: "test-det",
        }
        return ModelInfo(
            model_name=name_map.get(model_type, "test-model"),
            model_type=model_type,
            resolution=640,
            precision=Precision.FP32,
            model_path=model_path,
        )

    return _create


# ── Helpers ──────────────────────────────────────────────────────────────────


def _create_seg_test_model(path: Path) -> Path:
    """Create a test segmentation model with 2 outputs."""
    input_shape = [1, 3, 640, 640]
    input_layer = opset10.parameter(input_shape, np.float32, name="images")

    flatten = opset10.reshape(
        input_layer,
        opset10.constant(np.array([1, -1], dtype=np.int64)),
        special_zero=False,
    )

    # Output 1: [1, 84, 1792]
    slice_start = opset10.constant(np.array([0, 0], dtype=np.int64))
    slice_end = opset10.constant(np.array([1, 150528], dtype=np.int64))
    slice_step = opset10.constant(np.array([1, 1], dtype=np.int64))
    sliced = opset10.slice(flatten, slice_start, slice_end, slice_step)
    shape1 = opset10.constant(np.array([1, 84, 1792], dtype=np.int64))
    output1 = opset10.reshape(sliced, shape1, special_zero=False)
    output1.set_friendly_name("output0")

    # Output 2: [1, 32, 80, 80]
    slice_start2 = opset10.constant(np.array([0, 150528], dtype=np.int64))
    slice_end2 = opset10.constant(np.array([1, 355328], dtype=np.int64))
    sliced2 = opset10.slice(flatten, slice_start2, slice_end2, slice_step)
    shape2 = opset10.constant(np.array([1, 32, 80, 80], dtype=np.int64))
    output2 = opset10.reshape(sliced2, shape2, special_zero=False)
    output2.set_friendly_name("output1")

    model = ov.Model([output1, output2], [input_layer], "test_seg_model")
    ov.serialize(model, str(path))

    return path
