"""Validation helpers for event mesh contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable, Mapping


def validate_required_str(value: str, field_name: str) -> None:
    """Validate a required non-empty string field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required")


def validate_optional_non_negative_int(value: int | None, field_name: str) -> None:
    """Validate an optional integer field that must be non-negative."""
    if value is None:
        return
    if not isinstance(value, int):
        raise ValueError(f"{field_name} must be an int when provided")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")


def validate_datetime(value: datetime, field_name: str) -> None:
    """Validate a datetime instance."""
    if not isinstance(value, datetime):
        raise ValueError(f"{field_name} must be a datetime")


def validate_payload_keys_not_in_header(
    payload: Mapping[str, Any],
    header_field_names: Iterable[str],
) -> None:
    """Ensure payload keys do not shadow header fields."""
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping")

    header_keys = set(header_field_names)
    payload_keys = set(payload.keys())
    duplicates = header_keys & payload_keys
    if duplicates:
        duplicates_str = ", ".join(sorted(duplicates))
        raise ValueError(
            f"Payload cannot duplicate header fields: {duplicates_str}"
        )
