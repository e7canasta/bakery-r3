"""
BDD Tests for Inference Pool (shared execution slots).

Feature: Pool Preload
    Background: Compile model once, create N slots

Feature: Slot Acquisition
    Background: Thread-safe acquire/release with timeout

Feature: Pool Status
    Background: Observable slot availability
"""

import pytest
from pathlib import Path
from queue import Queue
from threading import Thread, Barrier
import time

import numpy as np
import openvino as ov
from openvino.runtime import opset10

from bakery_engine_pool import OpenVINOPool, OpenVINOSlot
from bakery_runtime_contracts import InferenceSlotUnavailable, PoolModelStatus


class TestPoolPreloadBehavior:
    """
    Feature: Pool Preload
    Background: Compile model once, create N slots
    """

    def test_preload_creates_slots(self, tmp_path):
        """
        Scenario: Preload creates requested number of slots
            Given an empty pool
            When I preload a model with n_slots=3
            Then pool_status should show 3 total slots
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")

        # When
        pool.preload("test-model", str(model_path), n_slots=3)

        # Then
        status = pool.pool_status()
        assert "test-model" in status
        assert status["test-model"].total_slots == 3
        assert status["test-model"].available_slots == 3

        pool.shutdown()

    def test_preload_raises_on_missing_model(self, tmp_path):
        """
        Scenario: Preload fails with missing model
            Given an empty pool
            When I preload a non-existent model path
            Then should raise FileNotFoundError
        """
        # Given
        pool = OpenVINOPool(device="CPU")

        # When/Then
        with pytest.raises(FileNotFoundError):
            pool.preload("missing", str(tmp_path / "nonexistent.xml"), n_slots=1)

        pool.shutdown()

    def test_preload_raises_on_duplicate_model_id(self, tmp_path):
        """
        Scenario: Duplicate preload fails
            Given a pool with a preloaded model
            When I preload the same model_id again
            Then should raise ValueError
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)

        # When/Then
        with pytest.raises(ValueError, match="already preloaded"):
            pool.preload("test-model", str(model_path), n_slots=1)

        pool.shutdown()

    def test_preload_raises_on_invalid_n_slots(self, tmp_path):
        """
        Scenario: Invalid n_slots fails
            Given an empty pool
            When I preload with n_slots=0
            Then should raise ValueError
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")

        # When/Then
        with pytest.raises(ValueError, match="n_slots must be >= 1"):
            pool.preload("test-model", str(model_path), n_slots=0)

        pool.shutdown()


class TestSlotAcquisitionBehavior:
    """
    Feature: Slot Acquisition
    Background: Thread-safe acquire/release with timeout
    """

    def test_acquire_returns_slot_when_available(self, tmp_path):
        """
        Scenario: Acquire succeeds with available slot
            Given a pool with 2 slots
            When I acquire a slot
            Then should return an InferenceSlot
            And available slots should decrease by 1
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=2)

        # When
        slot = pool.acquire("test-model", timeout_ms=100)

        # Then
        assert slot is not None
        assert isinstance(slot, OpenVINOSlot)
        status = pool.pool_status()
        assert status["test-model"].available_slots == 1

        slot.release()
        pool.shutdown()

    def test_acquire_returns_none_on_timeout(self, tmp_path):
        """
        Scenario: Acquire times out when no slots available
            Given a pool with 1 slot that is acquired
            When I try to acquire another slot with timeout=50ms
            Then should return None
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)
        slot1 = pool.acquire("test-model", timeout_ms=100)

        # When
        start = time.time()
        slot2 = pool.acquire("test-model", timeout_ms=50)
        elapsed = (time.time() - start) * 1000

        # Then
        assert slot2 is None
        assert elapsed >= 45  # Allow some tolerance

        slot1.release()
        pool.shutdown()

    def test_acquire_raises_on_unknown_model(self, tmp_path):
        """
        Scenario: Acquire fails for unknown model
            Given an empty pool
            When I acquire an unknown model_id
            Then should raise KeyError
        """
        # Given
        pool = OpenVINOPool(device="CPU")

        # When/Then
        with pytest.raises(KeyError, match="not preloaded"):
            pool.acquire("unknown-model", timeout_ms=10)

        pool.shutdown()

    def test_release_returns_slot_to_pool(self, tmp_path):
        """
        Scenario: Release makes slot available again
            Given a pool with 1 acquired slot
            When I release the slot
            Then available slots should return to 1
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)
        slot = pool.acquire("test-model", timeout_ms=100)
        assert pool.pool_status()["test-model"].available_slots == 0

        # When
        slot.release()

        # Then
        status = pool.pool_status()
        assert status["test-model"].available_slots == 1

        pool.shutdown()

    def test_slot_context_manager_releases_on_exit(self, tmp_path):
        """
        Scenario: Context manager releases slot automatically
            Given a pool with 1 slot
            When I use the slot as a context manager
            Then slot should be released on exit
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)

        # When
        with pool.acquire("test-model", timeout_ms=100) as slot:
            assert pool.pool_status()["test-model"].available_slots == 0
            # Use slot
            tensor = np.random.randn(1, 3, 640, 640).astype(np.float32)
            result = slot.infer(tensor)
            assert isinstance(result, dict)

        # Then
        status = pool.pool_status()
        assert status["test-model"].available_slots == 1

        pool.shutdown()

    def test_slot_context_manager_releases_on_exception(self, tmp_path):
        """
        Scenario: Context manager releases slot on exception
            Given a pool with 1 slot
            When an exception occurs inside the context
            Then slot should still be released
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)

        # When/Then
        with pytest.raises(ValueError):
            with pool.acquire("test-model", timeout_ms=100) as slot:
                raise ValueError("Test exception")

        # Slot should be released
        status = pool.pool_status()
        assert status["test-model"].available_slots == 1

        pool.shutdown()


class TestSlotInferenceBehavior:
    """
    Feature: Slot Inference
    Background: Execute inference on acquired slot
    """

    def test_slot_infer_returns_outputs(self, tmp_path):
        """
        Scenario: Slot inference produces outputs
            Given a pool with a preloaded model
            When I acquire a slot and run inference
            Then should return dict with outputs
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml", num_outputs=2)
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)

        # When
        with pool.acquire("test-model", timeout_ms=100) as slot:
            tensor = np.random.randn(1, 3, 640, 640).astype(np.float32)
            outputs = slot.infer(tensor)

        # Then
        assert isinstance(outputs, dict)
        assert len(outputs) == 2

        pool.shutdown()

    def test_slot_infer_raises_after_release(self, tmp_path):
        """
        Scenario: Inference on released slot fails
            Given a released slot
            When I try to infer
            Then should raise RuntimeError
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)
        slot = pool.acquire("test-model", timeout_ms=100)
        slot.release()

        # When/Then
        with pytest.raises(RuntimeError, match="has been released"):
            tensor = np.random.randn(1, 3, 640, 640).astype(np.float32)
            slot.infer(tensor)

        pool.shutdown()


class TestConcurrentAccessBehavior:
    """
    Feature: Concurrent Access
    Background: Multiple threads sharing pool slots
    """

    def test_multiple_threads_share_slots(self, tmp_path):
        """
        Scenario: Multiple threads can share slots
            Given a pool with 2 slots
            When 4 threads each run 5 inferences
            Then all inferences should complete
            And total_inferences should be 20
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=2)

        results = Queue()
        barrier = Barrier(4)

        def worker(worker_id):
            barrier.wait()  # Sync start
            for i in range(5):
                slot = pool.acquire("test-model", timeout_ms=1000)
                if slot:
                    try:
                        tensor = np.random.randn(1, 3, 640, 640).astype(np.float32)
                        output = slot.infer(tensor)
                        results.put((worker_id, i, True))
                    finally:
                        slot.release()
                else:
                    results.put((worker_id, i, False))

        # When
        threads = [Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        # Then
        completed = []
        while not results.empty():
            completed.append(results.get())

        assert len(completed) == 20
        assert all(success for _, _, success in completed)

        status = pool.pool_status()
        assert status["test-model"].total_inferences == 20

        pool.shutdown()


class TestPoolShutdownBehavior:
    """
    Feature: Pool Shutdown
    Background: Clean resource release
    """

    def test_shutdown_releases_resources(self, tmp_path):
        """
        Scenario: Shutdown clears pool state
            Given a pool with preloaded models
            When I call shutdown
            Then pool_status should be empty
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=2)

        # When
        pool.shutdown()

        # Then
        status = pool.pool_status()
        assert len(status) == 0

    def test_acquire_after_shutdown_raises(self, tmp_path):
        """
        Scenario: Acquire after shutdown fails
            Given a shutdown pool
            When I try to acquire
            Then should raise RuntimeError
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")
        pool = OpenVINOPool(device="CPU")
        pool.preload("test-model", str(model_path), n_slots=1)
        pool.shutdown()

        # When/Then
        with pytest.raises(RuntimeError, match="shutdown"):
            pool.acquire("test-model", timeout_ms=10)

    def test_pool_context_manager_calls_shutdown(self, tmp_path):
        """
        Scenario: Pool context manager calls shutdown
            Given a pool used as context manager
            When I exit the context
            Then pool should be shutdown
        """
        # Given
        model_path = _create_test_model(tmp_path / "model.xml")

        # When
        with OpenVINOPool(device="CPU") as pool:
            pool.preload("test-model", str(model_path), n_slots=1)
            slot = pool.acquire("test-model", timeout_ms=100)
            slot.release()

        # Then - accessing after context should fail
        with pytest.raises(RuntimeError, match="shutdown"):
            pool.acquire("test-model", timeout_ms=10)


# ── Helper: Create test OpenVINO model ───────────────────────────────────────


def _create_test_model(path: Path, input_shape=None, num_outputs=2) -> Path:
    """Create a test OpenVINO model."""
    if input_shape is None:
        input_shape = [1, 3, 640, 640]

    input_layer = opset10.parameter(input_shape, np.float32, name="images")

    # Flatten input: [1, 3, 640, 640] = 1,228,800 elements
    flatten = opset10.reshape(
        input_layer,
        opset10.constant(np.array([1, -1], dtype=np.int64)),
        special_zero=False,
    )

    outputs_list = []

    if num_outputs >= 1:
        # Output 1: [1, 84, 1792] = 150,528 elements
        slice_start = opset10.constant(np.array([0, 0], dtype=np.int64))
        slice_end = opset10.constant(np.array([1, 150528], dtype=np.int64))
        slice_step = opset10.constant(np.array([1, 1], dtype=np.int64))
        sliced = opset10.slice(flatten, slice_start, slice_end, slice_step)
        shape1 = opset10.constant(np.array([1, 84, 1792], dtype=np.int64))
        output1 = opset10.reshape(sliced, shape1, special_zero=False)
        output1.set_friendly_name("output0")
        outputs_list.append(output1)

    if num_outputs >= 2:
        # Output 2: [1, 32, 80, 80] = 204,800 elements
        slice_start2 = opset10.constant(np.array([0, 150528], dtype=np.int64))
        slice_end2 = opset10.constant(np.array([1, 355328], dtype=np.int64))
        sliced2 = opset10.slice(flatten, slice_start2, slice_end2, slice_step)
        shape2 = opset10.constant(np.array([1, 32, 80, 80], dtype=np.int64))
        output2 = opset10.reshape(sliced2, shape2, special_zero=False)
        output2.set_friendly_name("output1")
        outputs_list.append(output2)

    model = ov.Model(outputs_list, [input_layer], "test_model")
    ov.serialize(model, str(path))

    return path
