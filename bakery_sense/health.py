"""
Health monitoring and backpressure management for SenseRuntime.

BackpressureMonitor provides event-driven notifications when sustained
latency overload is detected, allowing consumers to adapt input rate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Callable


@dataclass(frozen=True)
class BackpressureEvent:
    """Event fired when backpressure state changes."""

    recommended_fps: float
    avg_latency_ms: float
    threshold_ms: float
    frames_over_threshold: int
    is_overloaded: bool
    timestamp: float = field(default_factory=time.monotonic)


BackpressureCallback = Callable[[BackpressureEvent], None]


@dataclass(frozen=True)
class BackpressureConfig:
    """Configuration for BackpressureMonitor."""

    latency_threshold_ms: float = 100.0
    check_interval_frames: int = 10
    escalation_factor: float = 1.5
    recovery_factor: float = 0.9
    target_fps: float = 30.0
    min_fps: float = 5.0
    recovery_threshold_frames: int = 20

    def __post_init__(self) -> None:
        if self.latency_threshold_ms <= 0:
            raise ValueError("latency_threshold_ms must be > 0")
        if self.check_interval_frames <= 0:
            raise ValueError("check_interval_frames must be > 0")
        if self.escalation_factor <= 1.0:
            raise ValueError("escalation_factor must be > 1.0")
        if not (0.0 < self.recovery_factor < 1.0):
            raise ValueError("recovery_factor must be between 0.0 and 1.0")
        if self.target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        if self.min_fps <= 0:
            raise ValueError("min_fps must be > 0")
        if self.min_fps > self.target_fps:
            raise ValueError("min_fps cannot be greater than target_fps")
        if self.recovery_threshold_frames <= 0:
            raise ValueError("recovery_threshold_frames must be > 0")


class BackpressureMonitor:
    """
    Event-driven backpressure monitor.

    Tracks per-frame latency and emits callback events when sustained overload
    or recovery conditions are detected.
    """

    def __init__(self, config: BackpressureConfig | None = None) -> None:
        self._config = config or BackpressureConfig()
        self._callbacks: list[BackpressureCallback] = []

        self._recommended_fps = self._config.target_fps
        self._frames_since_check = 0
        self._frames_over_threshold = 0
        self._frames_under_threshold = 0
        self._is_overloaded = False

        self._recent_latencies: deque[float] = deque(
            maxlen=max(self._config.check_interval_frames * 2, 1)
        )

    def register_callback(self, callback: BackpressureCallback) -> None:
        """Register a callback notified on state changes."""
        self._callbacks.append(callback)

    def unregister_callback(self, callback: BackpressureCallback) -> bool:
        """Remove a registered callback, returning True if it existed."""
        try:
            self._callbacks.remove(callback)
            return True
        except ValueError:
            return False

    def record_frame(self, latency_ms: float) -> None:
        """
        Record latency for one processed frame.

        This method should be called once per processed frame.
        """
        if latency_ms < 0:
            raise ValueError("latency_ms must be >= 0")

        self._recent_latencies.append(latency_ms)
        self._frames_since_check += 1

        if latency_ms > self._config.latency_threshold_ms:
            self._frames_over_threshold += 1
            self._frames_under_threshold = 0
        else:
            self._frames_under_threshold += 1

        if self._frames_since_check >= self._config.check_interval_frames:
            self._check_and_notify()
            self._frames_since_check = 0

    def _check_and_notify(self) -> None:
        avg_latency = self._get_avg_latency()
        should_notify = False
        frames_over_for_event = self._frames_over_threshold

        if self._frames_over_threshold >= self._config.check_interval_frames:
            if not self._is_overloaded or self._should_escalate_further(avg_latency):
                self._escalate()
                self._is_overloaded = True
                should_notify = True
            self._frames_over_threshold = 0
        elif self._frames_under_threshold >= self._config.recovery_threshold_frames:
            frames_over_for_event = 0
            if self._is_overloaded or self._recommended_fps < self._config.target_fps:
                self._recover()
                should_notify = True
                if self._recommended_fps >= self._config.target_fps:
                    self._is_overloaded = False
            self._frames_under_threshold = 0

        if should_notify:
            self._notify(avg_latency=avg_latency, frames_over=frames_over_for_event)

    def _should_escalate_further(self, avg_latency: float) -> bool:
        """Continue escalation if average latency remains well above threshold."""
        return avg_latency > self._config.latency_threshold_ms * 1.2

    def _escalate(self) -> None:
        new_fps = self._recommended_fps / self._config.escalation_factor
        self._recommended_fps = max(new_fps, self._config.min_fps)

    def _recover(self) -> None:
        new_fps = self._recommended_fps / self._config.recovery_factor
        self._recommended_fps = min(new_fps, self._config.target_fps)

    def _get_avg_latency(self) -> float:
        if not self._recent_latencies:
            return 0.0
        return sum(self._recent_latencies) / len(self._recent_latencies)

    def _notify(self, avg_latency: float, frames_over: int) -> None:
        event = BackpressureEvent(
            recommended_fps=self._recommended_fps,
            avg_latency_ms=avg_latency,
            threshold_ms=self._config.latency_threshold_ms,
            frames_over_threshold=frames_over,
            is_overloaded=self._is_overloaded,
        )
        for callback in tuple(self._callbacks):
            try:
                callback(event)
            except Exception:
                pass

    @property
    def recommended_fps(self) -> float:
        """Current recommended FPS."""
        return self._recommended_fps

    @property
    def is_overloaded(self) -> bool:
        """Whether the monitor currently considers the system overloaded."""
        return self._is_overloaded

    @property
    def avg_latency_ms(self) -> float:
        """Average latency over the recent latency window."""
        return self._get_avg_latency()

    def reset(self) -> None:
        """Reset monitor state to initial values."""
        self._recommended_fps = self._config.target_fps
        self._frames_since_check = 0
        self._frames_over_threshold = 0
        self._frames_under_threshold = 0
        self._is_overloaded = False
        self._recent_latencies.clear()

