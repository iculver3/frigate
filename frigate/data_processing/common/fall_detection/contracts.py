"""V1 interfaces shared by live and uploaded-video activity analysis.

Live timestamps are camera frame times; upload timestamps are presentation
seconds from clip start. Never use inference wall time for either. Track IDs
are scoped to their source and must not be reused across a stream reset.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION: Final = 1
SourceKind = Literal["live", "upload"]
Activity = Literal["possible_fall", "possible_slip"]
Verdict = Literal[
    "positive", "negative", "insufficient_evidence", "unavailable", "unvalidated"
]
JobStatus = Literal["queued", "running", "success", "failed", "cancelled"]
Point = tuple[float, float]
Box = tuple[float, float, float, float]
Affine = tuple[float, float, float, float, float, float]

# COCO-17, anatomical left/right from the person's perspective.
JOINT_NAMES: Final = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


class SourceKey(NamedTuple):
    """An independent live camera or offline analysis job."""

    source_kind: SourceKind
    source_id: str


class TrackKey(NamedTuple):
    """Identity for state that must never be shared across people or sources."""

    source_kind: SourceKind
    source_id: str
    track_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class _Sample:
    source_kind: SourceKind
    source_id: str
    track_id: str
    source_time_s: float

    @property
    def key(self) -> TrackKey:
        """Return the key used for window history and track expiry."""
        return TrackKey(self.source_kind, self.source_id, self.track_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackSample(_Sample):
    """One confirmed person, in full-frame pixel coordinates (origin top-left).

    The box is XYXY with exclusive right/bottom edges. The crop is an owned,
    contiguous HWC RGB uint8 copy, not a shared-memory view. Consumers treat
    pixels as read-only and do not retain them after observe() returns.
    The row-major affine (a,b,c,d,e,f) maps crop pixel (x,y) to frame pixel
    (a*x+b*y+c, d*x+e*y+f). Undo model letterboxing before this transform.
    """

    box_xyxy_px: Box
    crop_to_frame_transform: Affine
    crop: NDArray[np.uint8] = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseSample(_Sample):
    """Full-frame pixel joints, confidence [0,1], and mask in JOINT_NAMES order.

    A false mask entry is missing evidence, not a joint at the image origin.
    """

    joints_xy_px: tuple[Point, ...]
    confidences: tuple[float, ...]
    valid_mask: tuple[bool, ...]

    def __post_init__(self) -> None:
        if any(
            len(values) != len(JOINT_NAMES)
            for values in (self.joints_xy_px, self.confidences, self.valid_mask)
        ):
            raise ValueError("Expected one position, confidence and mask per joint")


@dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """Independent verdict for one action; evidence scores are not probabilities."""

    action: Activity
    verdict: Verdict
    model_version: str | None
    evidence_score: float | None = None
    onset_s: float | None = None
    # Only positive visual evidence of recovery sets this; loss is not recovery.
    recovery_s: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ActivityIncident:
    """Wire fields for a single action; updates retain the same incident ID."""

    incident_id: str
    source_kind: SourceKind
    source_id: str
    track_id: str
    action: Activity
    onset_s: float
    decision_s: float
    status: Literal["active", "recovered", "ended_unobserved"]
    evidence_score: float
    model_version: str
    end_s: float | None = None
    schema_version: Literal[1] = field(default=SCHEMA_VERSION, init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationResult:
    """Per-track decisions and zero or more idempotent incident updates."""

    assessments: tuple[Assessment, ...]
    incidents: tuple[ActivityIncident, ...]


class PoseEstimator(Protocol):
    def estimate(self, sample: TrackSample) -> PoseSample | None:
        """Return same-track, same-time joints or None for an ambiguous/missing pose."""
        ...


class TemporalClassifier(Protocol):
    def score(self, window: Sequence[PoseSample]) -> Assessment:
        """Score one action over a nonempty, time-ordered, single-track window."""
        ...


class ActivityEngine(Protocol):
    def observe(self, sample: TrackSample) -> ObservationResult:
        """Run pose once and assess falls and slips independently for this sample."""
        ...

    def end_track(self, key: TrackKey) -> ObservationResult:
        """Flush a track at expiry or EOF without inferring recovery from loss."""
        ...

    def reset(self, source: SourceKey) -> None:
        """Discard a source's history and stale work without affecting other sources."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipJobAccepted:
    """Body of a successful HTTP 202 clip submission."""

    id: str
    status: Literal["queued"] = "queued"


@dataclass(frozen=True, slots=True, kw_only=True)
class Coverage:
    """Counts of eligible person samples; dropped samples never imply a negative."""

    seen: int
    analyzed: int
    dropped: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipObjectSummary:
    """Detections of one label across sampled frames, not unique object counts."""

    label: str
    detections: int
    max_confidence: float
    first_s: float
    last_s: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipObjectResults:
    """A detector that did not run must not be mistaken for an empty scene."""

    detector_ran: bool = False
    sampled_frames: int = 0
    labels: tuple[ClipObjectSummary, ...] = ()
    truncated: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ClipJobResult:
    """Poll response, JSON-serializable via dataclasses.asdict.

    Classifier summaries are independent over the job's observed tracks. Use
    insufficient_evidence for inadequate coverage, not negative. Progress is
    analysis progress, not upload progress. Incident times are clip-relative.
    """

    id: str
    status: JobStatus
    progress_percent: float
    classifiers: tuple[Assessment, ...]
    coverage: Coverage
    incidents: tuple[ActivityIncident, ...]
    error_code: str | None = None
    objects: ClipObjectResults = field(default_factory=ClipObjectResults)
    schema_version: Literal[1] = field(default=SCHEMA_VERSION, init=False)
