"""SenseRuntime event emitter for semantic state transitions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from bakery_base.events import (
    EventEnvelope,
    EventHeader,
    EventKind,
    EventPublisher,
    NoOpPublisher,
    SCHEMA_VERSION,
)


class SenseEventEmitter:
    """Lightweight fail-open event emitter used by SenseRuntime."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        publisher: EventPublisher | None = None,
    ) -> None:
        self._run_id = run_id or str(uuid4())
        self._publisher = publisher or NoOpPublisher()

    @property
    def run_id(self) -> str:
        return self._run_id

    def emit(
        self,
        kind: EventKind,
        *,
        stream_id: str,
        frame_id: int,
        payload: dict[str, Any],
    ) -> None:
        envelope = EventEnvelope(
            header=EventHeader(
                event_id=str(uuid4()),
                kind=kind,
                schema_version=SCHEMA_VERSION,
                run_id=self._run_id,
                timestamp_utc=datetime.now(timezone.utc),
                source="sense",
                camera_id=stream_id,  # EventHeader uses camera_id
                frame_id=frame_id,
            ),
            payload=payload,
        )
        try:
            self._publisher.publish(envelope)
        except Exception:
            # Fail-open: event publication cannot break frame processing.
            pass

    def emit_gop_boundary(
        self,
        *,
        stream_id: str,
        frame_id: int,
        gop_size: int,
        frames_since_full: int,
    ) -> None:
        self.emit(
            EventKind.SENSE_GOP_BOUNDARY,
            stream_id=stream_id,
            frame_id=frame_id,
            payload={
                "gop_size": gop_size,
                "frames_since_full": frames_since_full,
            },
        )

    def emit_scene_stabilized(
        self,
        *,
        stream_id: str,
        frame_id: int,
        stability_score: float,
        threshold: float,
    ) -> None:
        self.emit(
            EventKind.SENSE_SCENE_STABILIZED,
            stream_id=stream_id,
            frame_id=frame_id,
            payload={
                "stability_score": stability_score,
                "threshold": threshold,
            },
        )

    def emit_scene_destabilized(
        self,
        *,
        stream_id: str,
        frame_id: int,
        stability_score: float,
        threshold: float,
    ) -> None:
        self.emit(
            EventKind.SENSE_SCENE_DESTABILIZED,
            stream_id=stream_id,
            frame_id=frame_id,
            payload={
                "stability_score": stability_score,
                "threshold": threshold,
            },
        )

    def emit_capability_met(
        self,
        *,
        stream_id: str,
        frame_id: int,
        capability: str,
        metric: float,
        threshold: float,
    ) -> None:
        self.emit(
            EventKind.SENSE_CAPABILITY_MET,
            stream_id=stream_id,
            frame_id=frame_id,
            payload={
                "capability": capability,
                "metric": metric,
                "threshold": threshold,
            },
        )

    def emit_capability_violated(
        self,
        *,
        stream_id: str,
        frame_id: int,
        capability: str,
        metric: float,
        threshold: float,
    ) -> None:
        self.emit(
            EventKind.SENSE_CAPABILITY_VIOLATED,
            stream_id=stream_id,
            frame_id=frame_id,
            payload={
                "capability": capability,
                "metric": metric,
                "threshold": threshold,
            },
        )
