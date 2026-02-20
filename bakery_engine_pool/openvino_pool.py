"""OpenVINO inference pool implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from threading import Lock
from typing import TYPE_CHECKING, Dict

from bakery_runtime_contracts import PoolModelStatus, model_id_from_info

if TYPE_CHECKING:
    from bakery_catalog import ModelRepository
    from bakery_catalog.model_info import ModelInfo
    from bakery_catalog.constants import FormatType

from bakery_engine_pool.openvino_slot import OpenVINOSlot


@dataclass
class _PooledModel:
    """Internal state for a preloaded model."""

    model_id: str
    compiled_model: object  # ov.CompiledModel
    slots: list[OpenVINOSlot] = field(default_factory=list)
    queue: Queue[OpenVINOSlot] = field(default_factory=Queue)
    total_inferences: int = 0


class OpenVINOPool:
    """
    Pool of shared OpenVINO inference execution slots.

    Compiles each model once and creates N InferRequest objects (slots) that
    can be shared across multiple consumers. Thread-safe acquire/release.

    Usage:
        pool = OpenVINOPool()
        pool.preload("yolo-seg@640", "/models/seg.xml", n_slots=4)

        # In inference code:
        slot = pool.acquire("yolo-seg@640", timeout_ms=100)
        if slot:
            with slot:
                result = slot.infer(tensor)
        # or handle None for cache fallback

    Implements the InferencePool protocol.
    """

    def __init__(self, device: str = "GPU") -> None:
        """
        Initialize the pool.

        Args:
            device: Target device for compilation ("GPU", "CPU", "AUTO").
                    Falls back to CPU if GPU unavailable.
        """
        self._device = device
        self._models: Dict[str, _PooledModel] = {}
        self._lock = Lock()
        self._shutdown = False

        # Lazy import openvino
        try:
            import openvino as ov

            self._ov = ov
            self._core = ov.Core()
        except ImportError as exc:
            raise RuntimeError(
                "openvino is not installed. Install bakery-engine-pool with openvino."
            ) from exc

    def preload(self, model_id: str, model_path: str, n_slots: int = 1) -> None:
        """
        Compile model once and create N execution slots.

        Args:
            model_id: Unique identifier for this model.
            model_path: Path to the OpenVINO IR model (.xml).
            n_slots: Number of concurrent execution slots to create.

        Raises:
            FileNotFoundError: If model_path does not exist.
            RuntimeError: If compilation fails or pool is shutdown.
            ValueError: If n_slots < 1 or model already preloaded.
        """
        if self._shutdown:
            raise RuntimeError("Pool has been shutdown")

        if n_slots < 1:
            raise ValueError(f"n_slots must be >= 1, got {n_slots}")

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        with self._lock:
            if model_id in self._models:
                raise ValueError(f"Model '{model_id}' already preloaded")

            # Read and compile model
            model = self._core.read_model(str(path))
            compiled_model = self._compile_with_fallback(model)

            # Create slots
            queue: Queue[OpenVINOSlot] = Queue()
            slots: list[OpenVINOSlot] = []

            for _ in range(n_slots):
                infer_request = compiled_model.create_infer_request()
                slot = OpenVINOSlot(infer_request, queue, model_id)
                slots.append(slot)
                queue.put(slot)

            self._models[model_id] = _PooledModel(
                model_id=model_id,
                compiled_model=compiled_model,
                slots=slots,
                queue=queue,
                total_inferences=0,
            )

    def preload_from_info(self, info: "ModelInfo", n_slots: int = 1) -> str:
        """
        Preload model from a catalog ModelInfo (preferred API).

        Derives model_id from ModelInfo and calls preload() with the resolved path.

        Args:
            info: ModelInfo from bakery_catalog describing the model.
            n_slots: Number of concurrent execution slots to create.

        Returns:
            The canonical model_id (for use with acquire()).

        Raises:
            FileNotFoundError: If info.model_path does not exist.
            RuntimeError: If compilation fails.
        """
        mid = model_id_from_info(info)
        self.preload(mid, str(info.model_path), n_slots)
        return mid

    def preload_from_catalog(
        self,
        repo: "ModelRepository",
        model_name: str,
        resolution: int,
        format: "FormatType" = "fp16",
        n_slots: int = 1,
    ) -> str:
        """
        One-step preload: fetch from catalog and compile.

        Args:
            repo: ModelRepository instance for model discovery.
            model_name: Model name (e.g., "yolo26n-seg").
            resolution: Input resolution (e.g., 640).
            format: Model format ("fp16", "int8", "onnx").
            n_slots: Number of concurrent execution slots to create.

        Returns:
            The canonical model_id (for use with acquire()).

        Raises:
            FileNotFoundError: If model not found in catalog.
            RuntimeError: If compilation fails.
        """
        info = repo.get(model_name, resolution, format)
        if info is None:
            raise FileNotFoundError(
                f"Model not found in catalog: {model_name} @ {resolution}px ({format})"
            )
        return self.preload_from_info(info, n_slots)

    def _compile_with_fallback(self, model) -> object:
        """Compile model with GPU fallback to CPU."""
        available_devices = self._core.available_devices

        if self._device == "GPU" and "GPU" in available_devices:
            try:
                return self._core.compile_model(model, "GPU")
            except RuntimeError:
                pass

        return self._core.compile_model(model, "CPU")

    def acquire(
        self, model_id: str, timeout_ms: float = 100.0
    ) -> OpenVINOSlot | None:
        """
        Acquire an available slot for the given model.

        Blocks up to timeout_ms waiting for a slot.

        Args:
            model_id: Model identifier passed to preload().
            timeout_ms: Maximum time to wait for a slot in milliseconds.

        Returns:
            OpenVINOSlot if available, None if timeout.

        Raises:
            KeyError: If model_id was not preloaded.
            RuntimeError: If pool has been shutdown.
        """
        if self._shutdown:
            raise RuntimeError("Pool has been shutdown")

        pooled = self._models.get(model_id)
        if pooled is None:
            raise KeyError(f"Model '{model_id}' not preloaded")

        try:
            slot = pooled.queue.get(timeout=timeout_ms / 1000.0)
            slot._reset()  # Reset released flag
            pooled.total_inferences += 1
            return slot
        except Empty:
            return None

    def pool_status(self) -> Dict[str, PoolModelStatus]:
        """Return status snapshot for all models in the pool."""
        with self._lock:
            return {
                model_id: PoolModelStatus(
                    model_id=model_id,
                    total_slots=len(pooled.slots),
                    available_slots=pooled.queue.qsize(),
                    total_inferences=pooled.total_inferences,
                )
                for model_id, pooled in self._models.items()
            }

    def shutdown(self) -> None:
        """Release all resources and compiled models."""
        with self._lock:
            self._shutdown = True
            self._models.clear()

    def __enter__(self) -> "OpenVINOPool":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit — calls shutdown."""
        self.shutdown()
