"""Single-worker activity engine, with bounded state and independent classifiers."""

import logging
import math
from collections import deque
from dataclasses import dataclass, field, replace
from uuid import uuid4

from .contracts import (
    Activity,
    ActivityIncident,
    Assessment,
    ObservationResult,
    PoseEstimator,
    PoseSample,
    SourceKey,
    TemporalClassifier,
    TrackKey,
    TrackSample,
    Verdict,
)
from .temporal import FallClassifier

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Track:
    window: deque[PoseSample]
    last_time: float = -math.inf
    active: dict[Activity, ActivityIncident] = field(default_factory=dict)
    last_close: dict[Activity, float] = field(default_factory=dict)

    def end(self) -> tuple[ActivityIncident, ...]:
        # end_s is unknown: the last observation is not the end of the action.
        updates = tuple(
            replace(i, status="ended_unobserved") for i in self.active.values()
        )
        for action in self.active:
            self.last_close[action] = self.last_time
        self.active.clear()
        self.window.clear()
        return updates


class PoseActivityEngine:
    """Call from one worker; the owner must end departed tracks and reset on PTZ/restart."""

    def __init__(
        self,
        pose_estimator: PoseEstimator | None = None,
        *,
        slip_classifier: TemporalClassifier | None = None,
        fall_classifier: TemporalClassifier | None = None,
        max_gap_s: float = 0.75,
        history_s: float = 4.0,
        max_samples: int = 128,
        max_tracks: int = 128,
        cooldown_s: float = 3.0,
    ) -> None:
        if not all(math.isfinite(x) for x in (max_gap_s, history_s, cooldown_s)) or (
            min(max_gap_s, history_s, max_samples, max_tracks) <= 0 or cooldown_s < 0
        ):
            raise ValueError("Invalid temporal history or capacity limits")
        self.pose_estimator = pose_estimator
        self.classifiers: dict[Activity, TemporalClassifier | None] = {
            "possible_fall": FallClassifier()
            if fall_classifier is None
            else fall_classifier,
            "possible_slip": slip_classifier,
        }
        self.max_gap_s, self.history_s, self.cooldown_s = (
            max_gap_s,
            history_s,
            cooldown_s,
        )
        self.max_tracks, self.max_samples = max_tracks, max_samples
        self._tracks: dict[TrackKey, _Track] = {}

    def _abstain(
        self, verdict: Verdict, updates: tuple[ActivityIncident, ...] = ()
    ) -> ObservationResult:
        return ObservationResult(
            assessments=tuple(
                Assessment(
                    action=a,
                    verdict=verdict if classifier is not None else "unavailable",
                    model_version=None,
                )
                for a, classifier in self.classifiers.items()
            ),
            incidents=updates,
        )

    def observe(self, sample: TrackSample) -> ObservationResult:
        """Run pose once; never retain a crop, splice tracks, or join evidence across gaps."""
        if self.pose_estimator is None:
            return self._abstain("unavailable")
        t = sample.source_time_s
        if not math.isfinite(t) or t < 0:
            return self._abstain("insufficient_evidence")
        track = self._tracks.get(sample.key)
        if track is None:
            # A result belongs to this track. Do not evict another active incident
            # here, since its sink may belong to a different source.
            if len(self._tracks) >= self.max_tracks:
                return self._abstain("insufficient_evidence")
            self._tracks[sample.key] = track = _Track(deque(maxlen=self.max_samples))
        if t <= track.last_time:
            return self._abstain("insufficient_evidence")
        updates = list(track.end()) if t - track.last_time > self.max_gap_s else []
        track.last_time = t
        try:
            pose = self.pose_estimator.estimate(sample)
        except Exception:
            # Third-party provider errors can differ by backend. Contain them at
            # the worker boundary so the live tracker is never taken down.
            logger.debug("Activity pose provider failed", exc_info=True)
            return self._abstain("unavailable", (*updates, *track.end()))
        if (
            not isinstance(pose, PoseSample)
            or pose.key != sample.key
            or pose.source_time_s != t
            or not any(pose.valid_mask)
            or not all(0 <= confidence <= 1 for confidence in pose.confidences)
            or any(
                valid and not all(map(math.isfinite, point))
                for valid, point in zip(pose.valid_mask, pose.joints_xy_px)
            )
        ):
            return self._abstain("insufficient_evidence", (*updates, *track.end()))
        track.window.append(pose)
        while t - track.window[0].source_time_s > self.history_s:
            track.window.popleft()
        window = tuple(track.window)
        assessments = []
        for action, classifier in self.classifiers.items():
            if classifier is None:
                assessment = Assessment(
                    action=action, verdict="unavailable", model_version=None
                )
            else:
                try:
                    assessment = classifier.score(window)
                    self._validate(action, assessment, window[0].source_time_s, t)
                except Exception:
                    logger.debug("Activity classifier %s failed", action, exc_info=True)
                    assessment = Assessment(
                        action=action, verdict="unavailable", model_version=None
                    )
            assessments.append(assessment)
            updates.extend(self._apply(track, sample, assessment))
        return ObservationResult(
            assessments=tuple(assessments), incidents=tuple(updates)
        )

    @staticmethod
    def _validate(action: Activity, a: Assessment, first: float, now: float) -> None:
        if (
            a.action != action
            or a.verdict
            not in (
                "positive",
                "negative",
                "unavailable",
                "unvalidated",
                "insufficient_evidence",
            )
            or (a.evidence_score is not None and not 0 <= a.evidence_score <= 1)
            or (a.onset_s is not None and not first <= a.onset_s <= now)
            or (a.recovery_s is not None and not first <= a.recovery_s <= now)
            or (
                a.recovery_s is not None
                and a.onset_s is not None
                and a.recovery_s < a.onset_s
            )
            or (
                a.verdict == "positive"
                and (
                    not a.model_version or a.onset_s is None or a.evidence_score is None
                )
            )
        ):
            raise ValueError("Classifier returned an invalid assessment")

    def _apply(
        self, track: _Track, sample: TrackSample, a: Assessment
    ) -> list[ActivityIncident]:
        action = a.action
        updates = []
        incident = track.active.get(action)
        if (
            a.verdict == "positive"
            and incident is None
            and a.onset_s is not None
            and a.evidence_score is not None
            and a.model_version
            and a.onset_s > track.last_close.get(action, -math.inf) + self.cooldown_s
        ):
            incident = ActivityIncident(
                incident_id=uuid4().hex,
                source_kind=sample.source_kind,
                source_id=sample.source_id,
                track_id=sample.track_id,
                action=action,
                onset_s=a.onset_s,
                decision_s=sample.source_time_s,
                status="active",
                evidence_score=a.evidence_score,
                model_version=a.model_version,
            )
            updates.append(incident)
            track.active[action] = incident
        if (
            incident is not None
            and a.model_version == incident.model_version
            and a.verdict in ("positive", "negative")
            and a.recovery_s is not None
            and a.recovery_s >= incident.onset_s
        ):
            updates.append(replace(incident, status="recovered", end_s=a.recovery_s))
            del track.active[action]
            track.last_close[action] = sample.source_time_s
        return updates

    def end_track(self, key: TrackKey) -> ObservationResult:
        """Forget the track and return terminal updates once; loss is not recovery."""
        track = self._tracks.pop(key, None)
        return ObservationResult(
            assessments=(), incidents=track.end() if track is not None else ()
        )

    def reset(self, source: SourceKey) -> None:
        """Discard all evidence for this camera/job without affecting other sources."""
        for key in list(self._tracks):
            if (key.source_kind, key.source_id) == source:
                del self._tracks[key]
