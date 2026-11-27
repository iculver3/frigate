"""Replay the upload geometry candidate on held-out, exhaustively labeled traces.

From the repository root run ``python3 -m
frigate.data_processing.common.fall_detection.fall_evaluation --schema manifest``
(also ``--schema trace`` or ``--candidate-info``). Before evaluation, agree
targets and archive the exact manifest SHA-256 independently of the report.
Run with ``--manifest FILE --manifest-sha256 LOCK``. Pose traces must come from
the declared upload extraction pipeline; preserve actual PTS, empty frames,
tracker IDs, crop drops and null poses. Do not use private normal uploads.
This tool does not train, load video, change approvals or publish incidents.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import engine, temporal
from .contracts import Assessment, PoseSample, TemporalClassifier, TrackKey, TrackSample
from .slip import Digest, Identifier
from .slip_evaluation import Joints, Seconds

Label = Literal["fall", "sitting", "bending", "lying_down", "ordinary", "ambiguous"]
REQUIRED_LABELS = {"fall", "sitting", "bending", "lying_down", "ordinary"}


class _Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class FallEvent(_Schema):
    """Independent human annotation; falling is labeled even with no detection."""

    person_id: Identifier
    label: Label
    onset_s: Seconds
    end_s: Seconds
    occluded: bool
    person_detected_during_event: bool = Field(
        description="Primary person detection during [onset_s,end_s), not pose success"
    )


class FallClip(_Schema):
    """One exhaustively annotated segment on its camera's common source timeline."""

    id: Identifier
    split: Literal["train", "tune", "heldout"]
    camera: Identifier
    session: Identifier
    camera_start_s: Seconds
    duration_s: float = Field(gt=0, le=600)
    people: list[Identifier]
    events: list[FallEvent]
    clip_sha256: Digest
    trace_file: Identifier
    trace_sha256: Digest

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        """Do not score competing ground truth for the same person and instant."""
        if len(set(self.people)) != len(self.people):
            raise ValueError("Duplicate person in clip")
        ends: dict[str, float] = {}
        for e in sorted(self.events, key=lambda e: e.onset_s):
            if (
                e.person_id not in self.people
                or not ends.get(e.person_id, 0)
                <= e.onset_s
                < e.end_s
                <= self.duration_s
            ):
                raise ValueError(
                    "Invalid event subject or overlapping/out-of-clip label"
                )
            ends[e.person_id] = e.end_s
        return self


class Targets(_Schema):
    """Pre-agreed event counts, exposure and operating limits; no defaults."""

    min_falls: int = Field(gt=0)
    min_camera_hours: float = Field(gt=0)
    min_precision: float = Field(gt=0, le=1)
    min_recall: float = Field(gt=0, le=1)
    max_false_alerts_per_camera_hour: Seconds
    max_p95_decision_delay_s: Seconds


class FallManifest(_Schema):
    """Freeze annotations, exposure, thresholds, model and extraction settings."""

    format: Literal["frigate-upload-fall-split-v1"]
    data_kind: Literal["permissioned_heldout", "synthetic"]
    provenance: Identifier = Field(description="Dataset source and evaluation rights")
    pipeline_version: Identifier = Field(
        description="Revision/configuration of decoder, detector, tracker and pose extraction"
    )
    detector_sha256: Digest
    pose_sha256: Digest
    candidate_version: Identifier
    candidate_sha256: Digest
    sample_hz: Literal[5]
    max_gap_s: float = Field(gt=0, le=5)
    history_s: float = Field(gt=0, le=30)
    cooldown_s: float = Field(ge=0, le=300)
    decision_grace_s: Seconds
    onset_tolerance_s: Seconds = Field(
        description="Allow last upright estimate this far before the annotated fall"
    )
    targets: Targets
    clips: list[FallClip]

    @model_validator(mode="after")
    def check_inventory(self) -> Self:
        """Reject leakage and double counting, including duplicated idle exposure."""
        if self.max_gap_s > self.history_s or not any(
            c.split == "heldout" for c in self.clips
        ):
            raise ValueError("Invalid history or no held-out clips")
        for key in ("id", "clip_sha256"):
            if len({getattr(c, key) for c in self.clips}) != len(self.clips):
                raise ValueError(f"Duplicate clip {key}")
        ends: dict[str, float] = {}
        owners: dict[tuple[str, str], str] = {}
        for c in sorted(self.clips, key=lambda c: c.camera_start_s):
            if c.camera_start_s < ends.get(c.camera, 0):
                raise ValueError("Overlapping camera exposure")
            ends[c.camera] = c.camera_start_s + c.duration_s
            for group in (
                ("camera", c.camera),
                ("session", c.session),
                *(("person", p) for p in c.people),
            ):
                if owners.setdefault(group, c.split) != c.split:
                    raise ValueError(f"Cross-split leakage in {group[0]}")
        return self


class TrackedPerson(_Schema):
    """One measured track. The person association is for scoring only."""

    person_id: Identifier | None
    dropped: bool = Field(description="Invalid or overlapping crop; engine not called")
    pose: Joints | None


class SampledFrame(_Schema):
    """Every actual decoder sample, even if the primary detector saw no one."""

    time_s: Seconds
    tracks: Annotated[dict[Identifier, TrackedPerson], Field(max_length=128)]


class FallTrace(_Schema):
    """Clip-relative PTS, one decoder sample per occupied 5 Hz bucket, no filling."""

    format: Literal["frigate-upload-fall-trace-v1"]
    clip_sha256: Digest
    sample_hz: Literal[5]
    frames: Annotated[list[SampledFrame], Field(min_length=1, max_length=3000)]


def candidate_info() -> dict[str, str]:
    """Identify the exact default geometry, incident engine and expected RTMO model."""
    digest = hashlib.sha256()
    for module in (temporal, engine):
        if module.__file__ is None:
            raise ValueError("Candidate source unavailable for verification")
        digest.update(hashlib.sha256(Path(module.__file__).read_bytes()).digest())
    return {
        "candidate_version": temporal.MODEL_VERSION,
        "candidate_sha256": digest.hexdigest(),
        "pose_sha256": json.loads(
            Path(__file__).with_name("pose_model.json").read_text()
        )["sha256"],
    }


class _Candidate:
    # Only this offline adapter exposes otherwise shadow-only decisions.
    def __init__(self) -> None:
        self.classifier = temporal.UploadShadowFallClassifier().classifier

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        return self.classifier.evaluate(window)


class _RecordedPose:
    value: PoseSample | None = None

    def estimate(self, sample: TrackSample) -> PoseSample | None:
        return self.value


@dataclass(frozen=True)
class _Alert:
    track: str
    person: str | None
    onset_s: float
    decision_s: float


class ReplaySettings(Protocol):
    """Upload engine settings for offline trace replay."""

    @property
    def history_s(self) -> float: ...
    @property
    def cooldown_s(self) -> float: ...
    @property
    def max_gap_s(self) -> float: ...


class ReplayClip(Protocol):
    """Source identity, timeline and available associations for one replay."""

    @property
    def id(self) -> str: ...
    @property
    def clip_sha256(self) -> str: ...
    @property
    def duration_s(self) -> float: ...
    @property
    def people(self) -> Sequence[str]: ...
    @property
    def events(self) -> Sequence[FallEvent]: ...


def _replay(
    manifest: ReplaySettings,
    clip: ReplayClip,
    trace: FallTrace,
    *,
    classifier: TemporalClassifier | None = None,
) -> tuple[list[_Alert], Counter[str], list[Counter[str]]]:
    if trace.clip_sha256 != clip.clip_sha256 or trace.frames[0].time_s != 0:
        raise ValueError("Wrong clip identity or missing first sampled frame")
    recorded = _RecordedPose()
    replay = engine.PoseActivityEngine(
        recorded,
        fall_classifier=classifier if classifier is not None else _Candidate(),
        history_s=manifest.history_s,
        max_gap_s=manifest.max_gap_s,
        cooldown_s=manifest.cooldown_s,
    )
    coverage: Counter[str] = Counter()
    observed: list[Counter[str]] = [Counter() for _ in clip.events]
    events: dict[str, list[tuple[int, FallEvent]]] = defaultdict(list)
    for i, event in enumerate(clip.events):
        events[event.person_id].append((i, event))
    # Crops have already passed through RTMO; the recorded provider ignores pixels.
    unused_pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    last_bucket = -1
    alerts: list[_Alert] = []
    # If a track switches people, do not credit evidence spanning that switch.
    identities: dict[str, tuple[str | None, float]] = {}
    for frame in trace.frames:
        t = frame.time_s
        bucket = math.floor((t + 1e-8) * 5)
        if bucket <= last_bucket or t > clip.duration_s:
            raise ValueError("Invalid PTS: expected ordered upload 5 Hz buckets")
        last_bucket = bucket
        coverage["sampled_frames"] += 1
        coverage["frames_without_track"] += not frame.tracks
        for track in identities.keys() - frame.tracks.keys():
            replay.end_track(TrackKey("upload", clip.id, track))
            del identities[track]
        for track, data in frame.tracks.items():
            person = data.person_id
            if person is not None and person not in clip.people:
                raise ValueError("Unknown annotated trace subject")
            if track not in identities or identities[track][0] != person:
                identities[track] = person, t
            coverage["tracked_samples"] += 1
            spans = (
                [i for i, event in events[person] if event.onset_s <= t < event.end_s]
                if person is not None
                else []
            )
            for i in spans:
                if not clip.events[i].person_detected_during_event:
                    raise ValueError(
                        "Tracked person contradicts detector-miss annotation"
                    )
                observed[i]["tracked"] += 1
            if data.dropped:
                if data.pose is not None:
                    raise ValueError("Dropped crop cannot have a pose")
                coverage["dropped_crops"] += 1
                continue
            sample = TrackSample(
                source_kind="upload",
                source_id=clip.id,
                track_id=track,
                source_time_s=t,
                box_xyxy_px=(0, 0, 1, 1),
                crop_to_frame_transform=(1, 0, 0, 0, 1, 0),
                crop=unused_pixels,
            )
            p = data.pose
            recorded.value = (
                PoseSample(
                    source_kind="upload",
                    source_id=clip.id,
                    track_id=track,
                    source_time_s=t,
                    joints_xy_px=tuple(p.joints_xy_px),
                    confidences=tuple(p.confidences),
                    valid_mask=tuple(p.valid_mask),
                )
                if p is not None
                else None
            )
            if recorded.value is None:
                coverage["missing_pose"] += 1
            elif temporal.body(recorded.value) is not None:
                coverage["usable_geometry"] += 1
                for i in spans:
                    observed[i]["geometry"] += 1
            result = replay.observe(sample)
            fall = next(a for a in result.assessments if a.action == "possible_fall")
            if fall.verdict not in {"positive", "negative", "insufficient_evidence"}:
                raise ValueError("Fall candidate unavailable during replay")
            coverage[fall.verdict] += 1
            for incident in result.incidents:
                if incident.status == "active":
                    alerts.append(
                        _Alert(
                            track,
                            person
                            if incident.onset_s >= identities[track][1]
                            else None,
                            incident.onset_s,
                            incident.decision_s,
                        )
                    )
    coverage["nominal_5hz_buckets"] += max(
        last_bucket + 1, math.ceil(clip.duration_s * 5)
    )
    return alerts, coverage, observed


def _score(
    manifest: FallManifest,
    clip: FallClip,
    alerts: list[_Alert],
    observed: list[Counter[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    available = {i for i, e in enumerate(clip.events) if e.label == "fall"}
    decisions = []
    for alert in alerts:
        t = alert.decision_s
        context = next(
            (
                e
                for e in clip.events
                if e.person_id == alert.person and e.onset_s <= t < e.end_s
            ),
            None,
        )
        match = next(
            (
                i
                for i in sorted(available, key=lambda i: clip.events[i].end_s)
                if (e := clip.events[i]).person_id == alert.person
                and e.person_detected_during_event
                and observed[i]["tracked"]
                and e.onset_s <= t <= e.end_s + manifest.decision_grace_s
                and e.onset_s - manifest.onset_tolerance_s <= alert.onset_s < e.end_s
                and (context is None or context == e)
            ),
            None,
        )
        case = {
            "clip": clip.id,
            **asdict(alert),
            "context": context.label if context else "background",
        }
        if match is not None:
            available.remove(match)
            case.update(
                outcome="matched",
                event=match,
                delay_s=t - clip.events[match].onset_s,
            )
        elif context and context.label == "ambiguous":
            case.update(outcome="ignored_ambiguous")
        else:
            case.update(outcome="false_alert")
        decisions.append(case)
    misses = []
    for i in sorted(available):
        e = clip.events[i]
        if not e.person_detected_during_event:
            reason = "no_person_detection"
        elif not observed[i]["tracked"]:
            reason = "no_associated_track"
        elif not observed[i]["geometry"]:
            reason = "no_usable_geometry"
        else:
            reason = "no_matching_candidate"
        misses.append(
            {
                "clip": clip.id,
                "event": i,
                "person": e.person_id,
                "onset_s": e.onset_s,
                "occluded": e.occluded,
                "reason": reason,
            }
        )
    return decisions, misses


def evaluate(manifest_path: Path, manifest_sha256: str) -> dict[str, Any]:
    """Replay only held-out traces pinned to a separately locked manifest digest."""
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise ValueError("Frozen manifest checksum mismatch")
    manifest = FallManifest.model_validate_json(raw)
    identity = candidate_info()
    if any(getattr(manifest, k) != v for k, v in identity.items()):
        raise ValueError("Candidate implementation, version or RTMO checksum mismatch")
    coverage: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    event_coverage: dict[str, Counter[str]] = defaultdict(Counter)
    decisions: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    occluded_falls = 0
    seconds = 0.0
    root = manifest_path.parent.resolve()
    heldout = [c for c in manifest.clips if c.split == "heldout"]
    for clip in heldout:
        path = (root / clip.trace_file).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Trace outside dataset directory")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != clip.trace_sha256:
            raise ValueError("Trace checksum mismatch")
        alerts, windows, observed = _replay(
            manifest, clip, FallTrace.model_validate_json(raw)
        )
        coverage.update(windows)
        matched, missed = _score(manifest, clip, alerts, observed)
        decisions.extend(matched)
        misses.extend(missed)
        seconds += clip.duration_s
        labels.update(e.label for e in clip.events)
        for e, samples in zip(clip.events, observed):
            bucket = event_coverage[e.label]
            bucket["total"] += 1
            bucket["primary_person_detected"] += e.person_detected_during_event
            bucket["associated_track"] += samples["tracked"] > 0
            bucket["usable_geometry"] += samples["geometry"] > 0
        occluded_falls += sum(e.label == "fall" and e.occluded for e in clip.events)
    report: dict[str, Any] = {
        "format": "frigate-upload-fall-report-v1",
        "status": "unvalidated",
        **identity,
        "manifest_sha256": manifest_sha256,
        "data_kind": manifest.data_kind,
        "pipeline_version": manifest.pipeline_version,
        "detector_sha256": manifest.detector_sha256,
        "sample_hz": manifest.sample_hz,
        "heldout_clips": len(heldout),
        "coverage": dict(coverage),
        "event_coverage_by_label": {k: dict(v) for k, v in event_coverage.items()},
        "targets": manifest.targets.model_dump(),
    }
    if manifest.data_kind == "synthetic":
        return {**report, "reason": "synthetic_functional_check_only"}
    return {
        **report,
        **_metrics(
            manifest.targets,
            seconds,
            labels,
            occluded_falls,
            decisions,
            misses,
            {k for k, v in event_coverage.items() if v["usable_geometry"]},
        ),
    }


def _metrics(
    target: Targets,
    seconds: float,
    labels: Counter[str],
    occluded_falls: int,
    decisions: list[dict[str, Any]],
    misses: list[dict[str, Any]],
    observed_labels: set[str],
) -> dict[str, Any]:
    delays = [c["delay_s"] for c in decisions if c["outcome"] == "matched"]
    tp = len(delays)
    fp = sum(c["outcome"] == "false_alert" for c in decisions)
    hours = seconds / 3600
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / labels["fall"] if labels["fall"] else None
    rate = fp / hours
    p95 = float(np.percentile(delays, 95)) if delays else None
    checks = {
        "required_labels": REQUIRED_LABELS <= labels.keys(),
        "observed_negative_controls": (REQUIRED_LABELS - {"fall"}) <= observed_labels,
        "occluded_falls": occluded_falls > 0,
        "fall_count": labels["fall"] >= target.min_falls,
        "camera_hours": hours >= target.min_camera_hours,
        "precision": precision is not None and precision >= target.min_precision,
        "recall": recall is not None and recall >= target.min_recall,
        "false_alert_rate": rate <= target.max_false_alerts_per_camera_hour,
        "decision_delay": p95 is not None and p95 <= target.max_p95_decision_delay_s,
    }
    return {
        "camera_hours": hours,
        "labeled_events": dict(labels),
        "missing_required_labels": sorted(REQUIRED_LABELS - labels.keys()),
        "occluded_falls": occluded_falls,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": len(misses),
        "precision": precision,
        "recall": recall,
        "false_alerts_per_camera_hour": rate,
        "p95_decision_delay_s": p95,
        "decisions": decisions,
        "misses": misses,
        "checks": checks,
        "meets_locked_targets": all(checks.values()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Print schema, identity or offline report; invalid inputs never yield metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--schema", choices=("manifest", "trace"))
    modes.add_argument("--candidate-info", action="store_true")
    modes.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args(argv)
    if args.schema:
        result = (
            FallManifest if args.schema == "manifest" else FallTrace
        ).model_json_schema()
    elif args.candidate_info:
        result = candidate_info()
    elif args.manifest_sha256:
        try:
            result = evaluate(args.manifest, args.manifest_sha256)
        except (ValueError, OSError) as error:
            print(json.dumps({"status": "unavailable", "reason": str(error)}))
            return 2
    else:
        parser.error("--manifest requires a previously frozen --manifest-sha256")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
