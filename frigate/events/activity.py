"""Merge camera-scoped activity incident transitions into existing event metadata."""

from typing import Any

MAX_EVENT_INCIDENTS = 32


def merge_activity(
    previous: list[dict[str, Any]], incident: dict[str, Any], camera: str, event_id: str
) -> list[dict[str, Any]] | None:
    """Return a new bounded summary list, or None for a duplicate or wrong owner."""
    if (
        incident.get("schema_version") != 1
        or incident.get("source_kind") != "live"
        or incident.get("source_id") != camera
        or incident.get("track_id") != event_id
        or not incident.get("incident_id")
        or incident.get("action") not in ("possible_fall", "possible_slip")
        or incident.get("status") not in ("active", "recovered", "ended_unobserved")
    ):
        return None
    if not isinstance(previous, list) or not all(
        isinstance(old, dict)
        and "incident_id" in old
        and "status" in old
        and "action" in old
        for old in previous
    ):
        return None
    for i, old in enumerate(previous):
        if old["incident_id"] == incident["incident_id"]:
            if (
                old["status"] != "active"
                or old["status"] == incident["status"]
                or old["action"] != incident["action"]
            ):
                return None
            return [*previous[:i], incident, *previous[i + 1 :]]
    # Keep the original summaries so replaying an evicted ID cannot reopen it.
    return [*previous, incident] if len(previous) < MAX_EVENT_INCIDENTS else None
