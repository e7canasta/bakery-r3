"""Tier 1/2/3 hardware-neutral protocol contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Protocol, Tuple, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from bakery_catalog.model_info import ModelInfo

from bakery_runtime_contracts.decoded import PoseDecoded, SegmentationDecoded
from bakery_runtime_contracts.preprocess import PreprocessMetadata


@runtime_checkable
class InferenceBackend(Protocol):
    """Tier 1: raw tensor inference contract implemented by engine adapters."""

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference on preprocessed tensor [1, 3, H, W]."""
        ...

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        ...


@runtime_checkable
class ProcessingBackend(Protocol):
    """Tier 2: processing contract implemented by ModelInstance-like wrappers."""

    def infer_tensor(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Run raw inference on preprocessed tensor [1, 3, H, W]."""
        ...

    def postprocess(
        self,
        raw_outputs: Dict[str, np.ndarray],
        metadata: PreprocessMetadata | dict,
    ) -> SegmentationDecoded | PoseDecoded:
        """Decode raw outputs into typed boundary output."""
        ...

    def get_input_shape(self) -> Tuple[int, int]:
        """Get model input resolution (H, W)."""
        ...


# ── Tier 3: Inference Pool Contracts ─────────────────────────────────────────


class InferenceSlotUnavailable(Exception):
    """Raised when no inference slot is available within timeout."""

    def __init__(self, model_id: str, timeout_ms: float = 0.0):
        self.model_id = model_id
        self.timeout_ms = timeout_ms
        super().__init__(
            f"No inference slot available for '{model_id}' within {timeout_ms}ms"
        )


@dataclass(frozen=True)
class PoolModelStatus:
    """Status snapshot for a single model in the pool."""

    model_id: str
    total_slots: int
    available_slots: int
    total_inferences: int


@runtime_checkable
class InferenceSlot(Protocol):
    """
    Handle to a single inference execution slot.

    Wraps an engine-specific execution context (e.g., OpenVINO InferRequest).
    Must be released after use to return to the pool. Supports context manager
    protocol for automatic release.
    """

    def infer(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """Execute inference on the slot's compiled model."""
        ...

    def release(self) -> None:
        """Return this slot to the pool."""
        ...

    def __enter__(self) -> "InferenceSlot":
        """Context manager entry."""
        ...

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit — releases slot."""
        ...


@runtime_checkable
class InferencePool(Protocol):
    """
    Protocol for managing shared inference execution slots.

    A pool compiles each model once and creates N execution slots (InferRequest
    objects in OpenVINO terms). Multiple consumers (stages, cameras) share these
    slots, reducing memory usage when the same model is used across multiple
    inference pipelines.
    """

    def preload(self, model_id: str, model_path: str, n_slots: int = 1) -> None:
        """
        Compile model once and create N execution slots (low-level API).

        Prefer preload_from_info() which derives model_id from ModelInfo.

        Args:
            model_id: Unique identifier for this model (e.g., "yolo26n-seg@640").
            model_path: Path to the model file (.xml for OpenVINO).
            n_slots: Number of concurrent execution slots to create.

        Raises:
            FileNotFoundError: If model_path does not exist.
            RuntimeError: If compilation fails.
        """
        ...

    def preload_from_info(self, info: "ModelInfo", n_slots: int = 1) -> str:
        """
        Preload model from a catalog ModelInfo (preferred API).

        Derives model_id as "{info.model_name}@{info.resolution}" and calls
        preload() with the resolved path.

        Args:
            info: ModelInfo from bakery_catalog describing the model.
            n_slots: Number of concurrent execution slots to create.

        Returns:
            The canonical model_id (for use with acquire()).

        Raises:
            FileNotFoundError: If info.model_path does not exist.
            RuntimeError: If compilation fails.
        """
        ...

    def acquire(self, model_id: str, timeout_ms: float = 100.0) -> InferenceSlot | None:
        """
        Acquire an available slot for the given model.

        Blocks up to timeout_ms waiting for a slot. Returns None if no slot
        becomes available within the timeout.

        Args:
            model_id: Model identifier passed to preload().
            timeout_ms: Maximum time to wait for a slot.

        Returns:
            InferenceSlot if available, None if timeout.

        Raises:
            KeyError: If model_id was not preloaded.
        """
        ...

    def pool_status(self) -> Dict[str, PoolModelStatus]:
        """Return status snapshot for all models in the pool."""
        ...

    def shutdown(self) -> None:
        """Release all resources and compiled models."""
        ...


def model_id_from_info(info: "ModelInfo") -> str:
    """
    Derive canonical pool model_id from ModelInfo.

    Format: "{model_name}@{resolution}"
    Example: "yolo26n-seg@640"
    """
    return f"{info.model_name}@{info.resolution}"


__all__ = [
    "InferenceBackend",
    "ProcessingBackend",
    "InferenceSlot",
    "InferenceSlotUnavailable",
    "InferencePool",
    "PoolModelStatus",
    "model_id_from_info",
]
