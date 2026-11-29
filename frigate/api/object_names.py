"""Object names visible in camera-scoped event history."""

from frigate.models import Event


def observed_object_names(
    cameras: list[str], object_type: str | None = None
) -> dict[str, list[str]]:
    """Build a viewer's catalog from observations, not installation-wide training data."""
    query = Event.select(Event.label, Event.sub_label).where(
        Event.camera.in_(cameras), Event.sub_label.is_null(False)
    )
    if object_type is not None:
        query = query.where(Event.label == object_type)
    names: dict[str, set[str]] = {}
    for label, sub_label in query.distinct().tuples():
        names.setdefault(label, set()).update(
            part.strip() for part in sub_label.split(",") if part.strip()
        )
    return {label: sorted(values) for label, values in names.items() if values}
