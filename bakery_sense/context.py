"""Stream context and per-stream state types."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class FrameContext:
    """Immutable frame request context provided by the consumer.

    This is a lightweight DTO for passing frame metadata. The stream_id
    is typically configured at SenseRuntime construction time, not per-frame.
    """

    frame_id: int
    timestamp: datetime = field(default_factory=datetime.now)
    hints: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.frame_id < 0:
            raise ValueError(f"frame_id must be >= 0, got {self.frame_id}")

    def with_hint(self, key: str, value: Any) -> "FrameContext":
        updated_hints = dict(self.hints)
        updated_hints[key] = value
        return FrameContext(
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            hints=updated_hints,
        )


# Backwards compatibility alias (deprecated)
def CameraContext(
    camera_id: str,
    frame_id: int,
    timestamp: datetime | None = None,
    hints: dict[str, Any] | None = None,
) -> FrameContext:
    """DEPRECATED: Use FrameContext instead.

    CameraContext is deprecated because stream_id is now configured at
    SenseRuntime construction time, not per-frame.
    """
    warnings.warn(
        "CameraContext is deprecated. Use FrameContext instead. "
        "Stream identification is now configured at SenseRuntime construction.",
        DeprecationWarning,
        stacklevel=2,
    )
    return FrameContext(
        frame_id=frame_id,
        timestamp=timestamp or datetime.now(),
        hints=hints or {},
    )


@dataclass
class StreamState:
    """Mutable internal state associated with one video stream."""

    stream_id: str
    last_full_frame_id: int = -1
    frames_since_full: int = 0
    scene_stability: float = 0.0
    cached_outputs: dict[str, Any] = field(default_factory=dict)
    last_process_timestamp: datetime | None = None
    total_frames_processed: int = 0

    def record_frame(self, frame_id: int, was_full: bool) -> None:
        self.total_frames_processed += 1
        self.last_process_timestamp = datetime.now()
        if was_full:
            self.last_full_frame_id = frame_id
            self.frames_since_full = 0
        else:
            self.frames_since_full += 1

    def should_force_full(self, gop_size: int) -> bool:
        return self.frames_since_full >= gop_size

    def clear_cache(self) -> None:
        self.cached_outputs.clear()
        self.frames_since_full = 0

    def update_stability(self, new_stability: float, alpha: float = 0.1) -> None:
        self.scene_stability = (
            alpha * new_stability + (1 - alpha) * self.scene_stability
        )


# Backwards compatibility alias (deprecated)
def CameraState(camera_id: str, **kwargs: Any) -> StreamState:
    """DEPRECATED: Use StreamState instead."""
    warnings.warn(
        "CameraState is deprecated. Use StreamState instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return StreamState(stream_id=camera_id, **kwargs)
