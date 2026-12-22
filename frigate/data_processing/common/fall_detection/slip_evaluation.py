"""Held-out slip evaluation on local, consented pose traces, not raw video.

From the repository root, run ``python3 -m
frigate.data_processing.common.fall_detection.slip_evaluation --schema split``
for the machine-readable split format (also: ``trace`` and ``model``). Run with
``--split SPLIT.json --model MODEL.json [--device CPU]`` to print a JSON report.
Freeze the split/threshold manifest before tuning and reference its exact byte
digest from the model spec. Do not add uploaded clips to this dataset.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import PoseSample
from .slip import CandidateSlipModel, Digest, Identifier, SlipModelSpec

Label = Literal[
    "slip_recovery",
    "slip_with_fall",
    "slip_other",
    "trip",
    "fall_without_slip",
    "hard_negative",
    "ambiguous",
]
POSITIVES = {"slip_recovery", "slip_with_fall", "slip_other"}
REQUIRED_LABELS = {
    "slip_recovery",
    "slip_with_fall",
    "trip",
    "fall_without_slip",
    "hard_negative",
}
Seconds = Annotated[float, Field(ge=0)]
Rate = Annotated[float, Field(ge=0, le=1)]


class _Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class LabelEvent(_Schema):
    """Exhaustive human annotation, in clip-local seconds, independent of detections."""

    person_id: Identifier
    label: Label
    onset_s: Seconds
    end_s: Seconds
    # Annotated from the primary detector, not inferred from sparse pose data.
    person_detected_during_event: bool


class Clip(_Schema):
    """One exhaustive, non-overlapping camera-time segment including idle time."""

    id: Identifier
    split: Literal["train", "tune", "heldout"]
    camera: Identifier
    session: Identifier
    people: list[Identifier]
    camera_start_s: Seconds = Field(
        description="Start on a common timeline for this camera across all sessions"
    )
    duration_s: float = Field(gt=0)
    lighting: Identifier
    viewpoint: Identifier
    occlusion: Identifier
    clip_sha256: Digest
    trace_file: Identifier
    trace_sha256: Digest
    events: list[LabelEvent]

    @model_validator(mode="after")
    def check_events(self) -> Self:
        """Require unique people and valid, non-overlapping per-person labels."""
        if len(set(self.people)) != len(self.people):
            raise ValueError("Duplicate person in clip")
        ends: dict[str, float] = {}
        for event in sorted(self.events, key=lambda e: e.onset_s):
            if (
                event.person_id not in self.people
                or not event.onset_s < event.end_s <= self.duration_s
            ):
                raise ValueError("Invalid event subject or interval")
            if event.onset_s < ends.get(event.person_id, 0):
                raise ValueError("Overlapping annotations for one person")
            ends[event.person_id] = event.end_s
        return self


class Targets(_Schema):
    """Locked acceptance targets, not chosen from held-out scores."""

    min_slips: int = Field(ge=1)
    min_precision: Rate
    min_recall: Rate
    max_false_alerts_per_camera_hour: Seconds
    max_p95_delay_s: Seconds


class SplitManifest(_Schema):
    """Frozen person/camera/session inventory; all splits must be represented."""

    format: Literal["frigate-slip-split-v1"]
    data_kind: Literal["permissioned_heldout", "synthetic"]
    pipeline_version: Identifier = Field(
        description="Identify the pinned detector, pose model and extraction configuration"
    )
    decision_grace_s: Seconds = Field(
        description="Allow a delayed decision up to this long after the labeled end"
    )
    cooldown_s: Seconds
    max_gap_s: float = Field(gt=0)
    max_history_samples: int = Field(ge=2, le=4096)
    history_s: float = Field(gt=0)
    targets: Targets
    clips: list[Clip]

    @model_validator(mode="after")
    def check_splits(self) -> Self:
        """Reject leakage and duplicated camera-hour exposure before scoring."""
        if {c.split for c in self.clips} != {"train", "tune", "heldout"}:
            raise ValueError("Expected train, tune and heldout inventories")
        ownership: dict[tuple[str, str], str] = {}
        for key in ("id", "clip_sha256"):
            if len({getattr(c, key) for c in self.clips}) != len(self.clips):
                raise ValueError(f"Duplicate clip {key}")
        ends: dict[str, float] = {}
        for clip in sorted(self.clips, key=lambda c: c.camera_start_s):
            if clip.camera_start_s < ends.get(clip.camera, 0):
                raise ValueError("Overlapping camera exposure")
            ends[clip.camera] = clip.camera_start_s + clip.duration_s
            keys = [
                ("camera", clip.camera),
                ("session", clip.session),
                *(("person", p) for p in clip.people),
            ]
            for group in keys:
                if ownership.setdefault(group, clip.split) != clip.split:
                    raise ValueError(f"Cross-split leakage in {group[0]}")
        return self


class Joints(_Schema):
    """V1 COCO-17 frame-space pose; masked coordinates are not observations."""

    joints_xy_px: Annotated[
        list[tuple[float, float]], Field(min_length=17, max_length=17)
    ]
    confidences: Annotated[list[Rate], Field(min_length=17, max_length=17)]
    valid_mask: Annotated[list[bool], Field(min_length=17, max_length=17)]


class Frame(_Schema):
    """One eligible tracker observation; null pose denotes a continuity break."""

    time_s: Seconds
    pose: Joints | None


class Track(_Schema):
    """Never join fragments, even when annotation identifies the same person."""

    id: Identifier
    person_id: Identifier | None = Field(
        description="Ground truth association used only for scoring, null for an unmatched detection"
    )
    frames: list[Frame]


class PoseTrace(_Schema):
    """Digest-pinned trace of the extraction pipeline, one file per held-out clip."""

    format: Literal["frigate-slip-trace-v1"]
    clip_sha256: Digest
    tracks: list[Track]


def load_trace(root: Path, clip: Clip) -> PoseTrace:
    """Read the exact local trace registered for this clip."""
    path = (root / clip.trace_file).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Trace must be local to the dataset directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != clip.trace_sha256:
        raise ValueError("Trace checksum mismatch")
    trace = PoseTrace.model_validate_json(raw)
    if trace.clip_sha256 != clip.clip_sha256 or len(
        {t.id for t in trace.tracks}
    ) != len(trace.tracks):
        raise ValueError("Trace clip or track identity mismatch")
    return trace


def track_windows(
    manifest: SplitManifest, clip: Clip, track: Track
) -> Iterator[tuple[float, tuple[PoseSample, ...]]]:
    """Yield the observed history at each timestamp, empty for a missing pose."""
    if track.person_id is not None and track.person_id not in clip.people:
        raise ValueError("Unknown trace subject")
    yield from observed_windows(
        track,
        clip.id,
        clip.duration_s,
        manifest.max_gap_s,
        manifest.history_s,
        manifest.max_history_samples,
    )


def observed_windows(
    track: Track,
    clip_id: str,
    duration_s: float,
    max_gap_s: float,
    history_s: float,
    max_samples: int,
) -> Iterator[tuple[float, tuple[PoseSample, ...]]]:
    """Replay one observed fragment without needing an annotated identity."""
    if any(a.time_s >= b.time_s for a, b in pairwise(track.frames)):
        raise ValueError("Out-of-order frames")
    history: deque[PoseSample] = deque(maxlen=max_samples)
    for frame in track.frames:
        t = frame.time_s
        if t > duration_s:
            raise ValueError("Frame outside clip")
        if frame.pose is None:
            history.clear()
            yield t, ()
            continue
        if history and t - history[-1].source_time_s > max_gap_s:
            history.clear()
        while history and t - history[0].source_time_s > history_s + 1e-8:
            history.popleft()
        history.append(
            PoseSample(
                source_kind="upload",
                source_id=clip_id,
                track_id=track.id,
                source_time_s=t,
                joints_xy_px=tuple(frame.pose.joints_xy_px),
                confidences=tuple(frame.pose.confidences),
                valid_mask=tuple(frame.pose.valid_mask),
            )
        )
        yield t, tuple(history)


@dataclass(frozen=True)
class _Alert:
    person: str | None
    decision: float


def _replay(
    model: CandidateSlipModel, manifest: SplitManifest, clip: Clip, trace: PoseTrace
) -> tuple[list[_Alert], Counter[str]]:
    alerts: list[_Alert] = []
    coverage: Counter[str] = Counter()
    for track in trace.tracks:
        # Missing observations end an active incident without inferring recovery.
        active, next_alert_s, last_time = False, -math.inf, -math.inf
        for t, history in track_windows(manifest, clip, track):
            if active and t - last_time > manifest.max_gap_s:
                active, next_alert_s = False, last_time + manifest.cooldown_s
            last_time = t
            if not history:
                if active:
                    active, next_alert_s = False, t + manifest.cooldown_s
                coverage["missing_pose"] += 1
                continue
            assessment = model.evaluate_window(history)
            coverage[assessment.verdict] += 1
            if assessment.verdict == "positive" and not active and t > next_alert_s:
                alerts.append(_Alert(track.person_id, t))
                active = True
            if (
                active
                and assessment.verdict in ("positive", "negative")
                and assessment.recovery_s is not None
            ):
                active = False
                next_alert_s = t + manifest.cooldown_s
    return sorted(alerts, key=lambda a: a.decision), coverage


def _fraction(n: int, total: int) -> dict[str, Any]:
    if not total:
        return {"n": n, "total": 0, "value": None, "wilson_95": None}
    p = n / total
    z = 1.959963984540054
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    delta = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denom
    return {
        "n": n,
        "total": total,
        "value": p,
        "wilson_95": [max(0.0, center - delta), min(1.0, center + delta)],
    }


@dataclass
class _Counts:
    seconds: float = 0
    clips: int = 0
    events: Counter[str] = field(default_factory=Counter)
    matched: Counter[str] = field(default_factory=Counter)
    false_by_context: Counter[str] = field(default_factory=Counter)
    ignored_ambiguous: int = 0
    detector_missed_slips: int = 0
    unmatched_without_detection: int = 0
    delays: list[float] = field(default_factory=list)
    coverage: Counter[str] = field(default_factory=Counter)

    def add(
        self,
        clip: Clip,
        alerts: Sequence[_Alert],
        coverage: Counter[str],
        grace_s: float,
    ) -> None:
        self.seconds += clip.duration_s
        self.clips += 1
        self.coverage.update(coverage)
        self.events.update(e.label for e in clip.events)
        self.detector_missed_slips += sum(
            e.label in POSITIVES and not e.person_detected_during_event
            for e in clip.events
        )
        unused = {i for i, e in enumerate(clip.events) if e.label in POSITIVES}
        for alert in alerts:
            t = alert.decision
            context = next(
                (
                    e
                    for e in clip.events
                    if e.person_id == alert.person and e.onset_s <= t < e.end_s
                ),
                None,
            )
            # Do not credit a late prediction during a labeled trip/negative.
            if context and context.label == "ambiguous":
                self.ignored_ambiguous += 1
                continue
            choices = [
                i
                for i in unused
                if clip.events[i].person_id == alert.person
                and clip.events[i].onset_s <= t <= clip.events[i].end_s + grace_s
                and (context is None or context == clip.events[i])
            ]
            if choices:
                idx = min(choices, key=lambda i: clip.events[i].end_s)
                event = clip.events[idx]
                unused.remove(idx)
                self.matched[event.label] += 1
                self.delays.append(t - event.onset_s)
            else:
                self.false_by_context[context.label if context else "background"] += 1
        self.unmatched_without_detection += sum(
            not clip.events[i].person_detected_during_event for i in unused
        )

    def report(self) -> dict[str, Any]:
        tp, fp = self.matched.total(), self.false_by_context.total()
        n = sum(self.events[label] for label in POSITIVES)
        return {
            "clips": self.clips,
            "camera_hours": self.seconds / 3600,
            "labeled_events": dict(self.events),
            "matched_events": dict(self.matched),
            "false_alerts": dict(self.false_by_context),
            "false_negatives": n - tp,
            "ignored_ambiguous_alerts": self.ignored_ambiguous,
            "slips_without_primary_person_detection": self.detector_missed_slips,
            "missed_slips_without_primary_person_detection": self.unmatched_without_detection,
            "coverage_windows": dict(self.coverage),
            "precision": _fraction(tp, tp + fp),
            "recall": _fraction(tp, n),
            "false_alerts_per_camera_hour": fp * 3600 / self.seconds,
            "decision_delay_s": {
                "n": len(self.delays),
                "p50": float(np.percentile(self.delays, 50)) if self.delays else None,
                "p95": float(np.percentile(self.delays, 95)) if self.delays else None,
            },
        }


def evaluate(split_path: Path, model: CandidateSlipModel) -> dict[str, Any]:
    """Replay the locked held-out split only. This report never authorizes release."""
    raw = split_path.read_bytes()
    manifest = SplitManifest.model_validate_json(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != model.spec.split_manifest_sha256:
        raise ValueError("Candidate not bound to this exact split manifest")
    counts = _Counts()
    strata: dict[str, dict[str, _Counts]] = {
        k: defaultdict(_Counts) for k in ("lighting", "viewpoint", "occlusion")
    }
    for clip in manifest.clips:
        if clip.split != "heldout":
            continue
        alerts, coverage = _replay(
            model, manifest, clip, load_trace(split_path.parent, clip)
        )
        counts.add(clip, alerts, coverage, manifest.decision_grace_s)
        for key, buckets in strata.items():
            buckets[getattr(clip, key)].add(
                clip, alerts, coverage, manifest.decision_grace_s
            )
    report: dict[str, Any] = {
        "status": "unvalidated",
        "evaluation_format": "frigate-slip-event-report-v1",
        "data_kind": manifest.data_kind,
        "split_sha256": digest,
        "model_manifest_sha256": model.manifest_sha256,
        "model": model.spec.model_dump(),
        "execution_device": model.runner.device_name,
        "pipeline": manifest.pipeline_version,
        "heldout_clips": counts.clips,
        "coverage_windows": dict(counts.coverage),
        "targets": manifest.targets.model_dump(),
    }
    if manifest.data_kind == "synthetic":
        report["reason"] = "synthetic_functional_check_only"
        return report
    result = counts.report()
    precision, recall, delay = (
        result["precision"]["value"],
        result["recall"]["value"],
        result["decision_delay_s"]["p95"],
    )
    targets = manifest.targets
    report["missing_required_labels"] = sorted(REQUIRED_LABELS - counts.events.keys())
    report["overall"] = result
    report["by_stratum"] = {
        k: {s: c.report() for s, c in buckets.items()} for k, buckets in strata.items()
    }
    report["meets_locked_targets"] = (
        not report["missing_required_labels"]
        and result["recall"]["total"] >= targets.min_slips
        and precision is not None
        and recall is not None
        and delay is not None
        and precision >= targets.min_precision
        and recall >= targets.min_recall
        and result["false_alerts_per_camera_hour"]
        <= targets.max_false_alerts_per_camera_hour
        and delay <= targets.max_p95_delay_s
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Print a schema or a reproducible report; missing inputs never score zero."""
    parser = argparse.ArgumentParser(description=__doc__)
    schemas: dict[str, type[BaseModel]] = {
        "model": SlipModelSpec,
        "split": SplitManifest,
        "trace": PoseTrace,
    }
    parser.add_argument("--schema", choices=schemas)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--device", default="CPU")
    args = parser.parse_args(argv)
    if args.schema:
        print(json.dumps(schemas[args.schema].model_json_schema(), indent=2))
        return 0
    if not (args.model and args.split):
        print(
            json.dumps({"status": "unavailable", "reason": "model_and_split_required"})
        )
        return 2
    try:
        result = evaluate(
            args.split, CandidateSlipModel.load(args.model, device=args.device)
        )
    except Exception as error:
        # Native runner errors may be provider-specific. Never emit partial
        # metrics after a failed inference or an invalid input.
        print(json.dumps({"status": "unavailable", "reason": str(error)}))
        return 2
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
