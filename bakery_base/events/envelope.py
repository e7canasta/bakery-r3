"""Canonical event envelope definitions."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime
from typing import Any

from .kinds import EventKind
from .validation import (
    validate_datetime,
    validate_optional_non_negative_int,
    validate_payload_keys_not_in_header,
    validate_required_str,
)

SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class EventHeader:
    """Fixed header for all emitted events."""

    event_id: str
    kind: EventKind
    run_id: str
    timestamp_utc: datetime
    source: str
    schema_version: str = SCHEMA_VERSION
    camera_id: str | None = None
    frame_id: int | None = None
    trace_id: str | None = None

    def __post_init__(self) -> None:
        validate_required_str(self.event_id, "event_id")
        validate_required_str(self.run_id, "run_id")
        validate_required_str(self.source, "source")
        validate_required_str(self.schema_version, "schema_version")
        validate_datetime(self.timestamp_utc, "timestamp_utc")
        validate_optional_non_negative_int(self.frame_id, "frame_id")
        if self.camera_id is not None:
            validate_required_str(self.camera_id, "camera_id")
        if self.trace_id is not None:
            validate_required_str(self.trace_id, "trace_id")


@dataclass(frozen=True)
class EventEnvelope:
    """Event payload wrapper with a stable header contract."""

    header: EventHeader
    payload: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.header, EventHeader):
            raise ValueError("header must be an EventHeader")
        header_fields = {field.name for field in fields(self.header)}
        validate_payload_keys_not_in_header(self.payload, header_fields)
