"""OpenVINO inference slot implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import numpy as np

if TYPE_CHECKING:
    from queue import Queue
    from openvino import InferRequest


class OpenVINOSlot:
    """
    Handle to a single OpenVINO InferRequest.

    Wraps an InferRequest and manages its lifecycle. When released, returns
    itself to the parent pool's queue for reuse by other consumers.

    Implements the InferenceSlot protocol and context manager protocol.
    """

    __slots__ = ("_infer_request", "_return_queue", "_model_id", "_released")

    def __init__(
        self,
        infer_request: "InferRequest",
        return_queue: "Queue[OpenVINOSlot]",
        model_id: str,
    ) -> None:
        self._infer_request = infer_request
        self._return_queue = return_queue
        self._model_id = model_id
        self._released = False

    def infer(self, tensor: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Execute inference on this slot's InferRequest.

        Args:
            tensor: Preprocessed input tensor [1, 3, H, W].

        Returns:
            Dictionary mapping output names to output arrays.

        Raises:
            RuntimeError: If slot has already been released.
        """
        if self._released:
            raise RuntimeError(
                f"Slot for '{self._model_id}' has been released and cannot be used"
            )

        result = self._infer_request.infer([tensor])

        outputs: Dict[str, np.ndarray] = {}
        for idx, output_tensor in enumerate(self._infer_request.model_outputs):
            try:
                output_name = output_tensor.get_any_name()
            except RuntimeError:
                output_name = f"output{idx}"
            outputs[output_name] = result[output_tensor]

        return outputs

    def release(self) -> None:
        """Return this slot to the pool's queue."""
        if self._released:
            return
        self._released = True
        self._return_queue.put(self)

    def _reset(self) -> None:
        """Internal: reset released flag when slot is reacquired."""
        self._released = False

    def __enter__(self) -> "OpenVINOSlot":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit — releases slot."""
        self.release()

    @property
    def model_id(self) -> str:
        """Model identifier this slot belongs to."""
        return self._model_id
