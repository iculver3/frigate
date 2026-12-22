"""Camera-scoped health incidents evaluated on the alert worker thread."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from frigate.alert_rules.store import VISUAL_HEALTH, Rule
from frigate.alert_rules.visual_health import VisualHealthTracker, VisualSample

# The watchdog resends every five seconds. Missing telemetry is not an outage.
HEARTBEAT_TTL = 35  # Includes the watchdog's 20-second stalled-read decision.
POLL_GAP = 6
Owner = tuple[str, str]


@dataclass(frozen=True)
class HealthSignal:
    camera: str
    source: str
    stream: str
    status: str
    mono: float
    rules: tuple[tuple[str, Rule], ...]


@dataclass
class Incident:
    rule: Rule
    capture: str | None = None
    heartbeat: float = float("-inf")
    confirmed_outage: bool = False
    drops: deque[float] = field(default_factory=deque)
    faults: set[tuple[str, str]] = field(default_factory=set)
    since: float | None = None
    last_poll: float | None = None
    fired: bool = False

    def clear_timer(self) -> None:
        self.since = None
        self.fired = False

    def capture_signal(self, status: str, mono: float) -> bool:
        """Return an edge match, without mistaking the first sample for a transition."""
        if mono < self.heartbeat:
            return False
        if mono - self.heartbeat > HEARTBEAT_TTL or status == "disabled":
            self.capture = None
            self.confirmed_outage = False
            self.drops.clear()
            self.clear_timer()
        old, self.capture, self.heartbeat = self.capture, status, mono
        if old == status:
            return False
        self.clear_timer()
        if old == "online" and status == "offline":
            self.confirmed_outage = True
            if self.rule.rule_type == "connection_instability":
                count, window = self.rule.disconnect_count, self.rule.window_seconds
                assert count is not None and window is not None
                while self.drops and self.drops[0] <= mono - window:
                    self.drops.popleft()
                crossed = len(self.drops) == count - 1
                self.drops.append(mono)
                if len(self.drops) > count:
                    self.drops.popleft()
                return crossed
        if status == "online":
            restored, self.confirmed_outage = self.confirmed_outage, False
            return self.rule.rule_type == "camera_restored" and restored
        if status == "offline" and self.rule.rule_type == "camera_offline":
            self.since = mono
        return False

    def recording_signal(self, source: str, stream: str, status: str) -> bool:
        """A healthy watchdog cannot clear a disk error on the same stream."""
        affected = any(s == stream for _, s in self.faults)
        if status == "disabled":
            self.faults.difference_update({("watchdog", stream), ("storage", stream)})
        elif status == "online":
            self.faults.discard((source, stream))
        else:
            self.faults.add((source, stream))
            return not affected
        return False

    def sustained(self, active: bool, mono: float) -> bool:
        if self.last_poll is not None and not 0 <= mono - self.last_poll <= POLL_GAP:
            self.clear_timer()
        self.last_poll = mono
        if not active:
            self.clear_timer()
            return False
        if self.since is None:
            self.since = mono
        return mono - self.since >= self.rule.duration_seconds and (
            not self.fired or self.rule.repeat_while_active
        )


class CameraHealth:
    """Own bounded state per active rule/camera and one visual reference per camera."""

    def __init__(
        self,
        capture_fps: Callable[[str], float | None],
        visual: Callable[[str, float], VisualSample | None],
        fire: Callable[[str, Rule, str, float, str], bool],
    ):
        self.capture_fps = capture_fps
        self.visual = visual
        self.fire = fire
        self.incidents: dict[Owner, Incident] = {}
        self.scenes: dict[str, tuple[tuple[int, ...], VisualHealthTracker]] = {}

    def incident(self, key: str, camera: str, rule: Rule) -> Incident:
        owner = (key, camera)
        current = self.incidents.get(owner)
        if current is None or current.rule is not rule:
            current = self.incidents[owner] = Incident(rule)
        return current

    def signal(self, key: str, rule: Rule, event: HealthSignal, now: float) -> None:
        state = self.incident(key, event.camera, rule)
        if event.stream == "detect":
            if event.status != "online":
                self.scenes.pop(event.camera, None)
            matched = state.capture_signal(event.status, event.mono)
        else:
            matched = state.recording_signal(event.source, event.stream, event.status)
        if matched:
            self.fire(key, rule, event.camera, now, f"{event.stream}:{event.mono}")

    def poll(
        self, active: dict[str, list[tuple[str, Rule]]], now: float, mono: float
    ) -> None:
        owners = {(key, cam) for cam, rules in active.items() for key, _ in rules}
        for owner in self.incidents.keys() - owners:
            del self.incidents[owner]
        for camera in self.scenes.keys() - active.keys():
            del self.scenes[camera]
        for camera, rules in active.items():
            self._poll_camera(camera, rules, now, mono)

    def _poll_camera(
        self, camera: str, rules: Iterable[tuple[str, Rule]], now: float, mono: float
    ) -> None:
        timed = []
        visual_ids = []
        for key, rule in rules:
            state = self.incident(key, camera, rule)
            if mono - state.heartbeat > HEARTBEAT_TTL:
                state.capture = None
            if rule.rule_type in VISUAL_HEALTH and state.capture == "online":
                visual_ids.append(id(rule))
            if rule.duration_seconds:
                timed.append((key, rule, state))
        observation = None
        if visual_ids:
            signature = tuple(visual_ids)
            scene = self.scenes.get(camera)
            if scene is None or scene[0] != signature:
                scene = self.scenes[camera] = (signature, VisualHealthTracker())
                for _, rule, state in timed:
                    if rule.rule_type in VISUAL_HEALTH:
                        state.clear_timer()
            observation = scene[1].update(self.visual(camera, now), mono)
        else:
            self.scenes.pop(camera, None)
        fps = (
            self.capture_fps(camera)
            if any(
                r.rule_type == "low_frame_rate" and st.capture == "online"
                for _, r, st in timed
            )
            else None
        )
        for key, rule, state in timed:
            if rule.rule_type == "camera_offline":
                active = state.capture == "offline"
            elif rule.rule_type == "low_frame_rate":
                active = (
                    state.capture == "online"
                    and fps is not None
                    and rule.minimum_fps is not None
                    and 0 < fps < rule.minimum_fps
                )
            else:
                active = state.capture == "online" and bool(
                    getattr(observation, rule.rule_type, False)
                )
            if state.sustained(active, mono):
                if self.fire(key, rule, camera, now, f"{rule.rule_type}:{mono}"):
                    state.fired = True
