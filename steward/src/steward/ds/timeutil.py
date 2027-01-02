"""ISO-8601 timestamps used by DS map queries."""

from __future__ import annotations

from datetime import datetime, timezone

from steward.ds.errors import DsError


def parse_time(value: object, field: str) -> datetime:
    """Parse a timezone-aware ISO-8601 timestamp.

    :param value: request field value.
    :param field: field name used in the error message.
    :returns: an aware datetime.
    """
    if not isinstance(value, str) or not value:
        raise DsError(400, "invalid_request", f"{field} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise DsError(400, "invalid_request", f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise DsError(400, "invalid_request", f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def format_time(value: datetime) -> str:
    """Format an aware datetime as UTC ISO-8601.

    :param value: timestamp to format.
    :returns: ISO-8601 text ending in ``+00:00``.
    """
    return value.astimezone(timezone.utc).isoformat()
