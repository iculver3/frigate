"""Per-camera zone transitions from complete tracking observations."""

from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from frigate.alert_rules.store import Rule, supports_zone_rule
from frigate.const import ALERT_FRAME_MAX_AGE

if TYPE_CHECKING:
    from frigate.config import CameraConfig
    from frigate.track.tracked_object import TrackedObject


@dataclass(frozen=True)
class ZoneMatch:
    key: str
    rule: Rule
    camera: str
    stamp: float
    token: str


class ZoneMonitor:
    """Owned by one camera tracker; never read mutable tracks outside its thread."""

    def __init__(self) -> None:
        self.previous: dict[str, tuple[Rule, frozenset[str]]] = {}
        self.stamp = 0.0

    def reset(self) -> None:
        """Require a new baseline after loss of trustworthy tracking."""
        self.previous.clear()

    def observe(
        self,
        camera: str,
        config: "CameraConfig",
        rules: tuple[tuple[str, Rule], ...],
        stamp: float,
        tracks: Collection["TrackedObject"],
    ) -> Iterator[ZoneMatch]:
        """Compare zone members only across consecutive, healthy observations."""
        if stamp <= self.stamp:
            return
        previous = self.previous if stamp - self.stamp < ALERT_FRAME_MAX_AGE else {}
        self.previous = {}
        self.stamp = stamp
        for key, rule in rules:
            if rule.camera not in ("all", camera) or not supports_zone_rule(
                config, rule
            ):
                continue
            members = frozenset(
                obj.obj_data["id"]
                for obj in tracks
                if not obj.false_positive
                and obj.obj_data.get("end_time") is None
                and rule.zone in obj.current_zones
                and rule.object_type in ("any", obj.obj_data["label"])
            )
            self.previous[key] = (rule, members)
            baseline = previous.get(key)
            if baseline is None or baseline[0] is not rule:
                continue
            old = baseline[1]
            if rule.permitted_hours is not None:
                entered = members - old
                if entered and not rule.permitted_hours.allows(stamp):
                    for track_id in sorted(entered):
                        yield ZoneMatch(key, rule, camera, stamp, f"{track_id}:{stamp}")
            elif (rule.rule_type == "zone_occupied" and members and not old) or (
                rule.rule_type == "zone_vacant" and old and not members
            ):
                yield ZoneMatch(key, rule, camera, stamp, str(stamp))
