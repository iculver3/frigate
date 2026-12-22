"""Extract offline traces from one registered research clip, not upload storage.

The operator supplies an inventory entry with its usage rights and exact clip
digest. Association of tracker IDs with annotated people requires human review.
Without an association the track remains unmatched; the extractor does not
guess the person's identity, activity, or event interval.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from frigate.jobs.activity_clip import (
    FrigateFileTracker,
    _frames,
    _intersects_crop,
    _sample,
)

from .contracts import PoseEstimator
from .fall_evaluation import FallTrace, SampledFrame, TrackedPerson
from .slip import Digest, Identifier
from .slip_evaluation import Frame, Joints, PoseTrace, Track

DETECTOR_DIGEST = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
LABEL_DIGEST = "0a46b4e03398728430273e2e9a19171d8de21280a20a9a3b2c6ffc8709dc4228"


class ResearchClip(BaseModel):
    """Clip path relative to the research inventory, with documented rights."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    clip_file: Identifier
    clip_sha256: Digest
    citation: Identifier
    license: Identifier
    # Keys are extractor track fragments, not cross-camera identities.
    associations: dict[Identifier, Identifier] = Field(default_factory=dict)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _models(root: Path, device: str) -> tuple[FrigateFileTracker, PoseEstimator]:
    from frigate.detectors.detector_config import ModelConfig
    from frigate.detectors.plugins.onnx import ONNXDetectorConfig

    from .model import load_pose_estimator

    detector, labels = root / "yolox_tiny.onnx", root / "yolox-coco80.txt"
    if _sha(detector) != DETECTOR_DIGEST or _sha(labels) != LABEL_DIGEST:
        raise ValueError(
            "Detector or COCO label checksum differs from the upload deployment"
        )
    model = ModelConfig(
        path=str(detector),
        labelmap_path=str(labels),
        width=416,
        height=416,
        input_tensor="nchw",
        input_pixel_format="bgr",
        input_dtype="float_denorm",
        model_type="yolox",
    )
    tracker = FrigateFileTracker.from_local_model(
        ONNXDetectorConfig(type="onnx", model=model, device=device), min_score=0.5
    )
    return tracker, load_pose_estimator(
        root / "rtmo-s.onnx", device, min_confidence=0.3
    )


def extract(
    clip: ResearchClip,
    frames: Iterable[tuple[float, float, np.ndarray | None]],
    tracker: FrigateFileTracker,
    estimator: PoseEstimator,
) -> tuple[PoseTrace, FallTrace]:
    """Retain timestamps, crop drops, pose loss and track expiry, never RGB pixels."""
    sampled: list[SampledFrame] = []
    histories: dict[str, Track] = {}
    active: dict[str, str] = {}
    for index, (pts, _, rgb) in enumerate(frames):
        if rgb is None:
            raise ValueError("Pixel frames required")
        boxes = tracker.update(rgb, pts).people
        if len(boxes) > 128:
            raise ValueError("Upload track limit exceeded")
        # Norfair may reuse a track after a missed detection; the upload
        # worker ends its history at the first sampled frame without a box.
        active = {k: v for k, v in active.items() if k in boxes}
        tracked = {}
        for track_id, box in boxes.items():
            key = active.setdefault(track_id, f"{track_id}:{index}")
            person = clip.associations.get(key)
            if key not in histories:
                histories[key] = Track(id=key, person_id=person, frames=[])
            sample = _sample(rgb, clip.clip_sha256, key, pts, box)
            dropped = sample is None or any(
                other != track_id and _intersects_crop(sample, other_box)
                for other, other_box in boxes.items()
            )
            joints = None
            if not dropped and sample is not None:
                pose = estimator.estimate(sample)
                if pose is not None:
                    joints = Joints(
                        joints_xy_px=list(pose.joints_xy_px),
                        confidences=list(pose.confidences),
                        valid_mask=list(pose.valid_mask),
                    )
                histories[key].frames.append(Frame(time_s=pts, pose=joints))
            tracked[key] = TrackedPerson(person_id=person, dropped=dropped, pose=joints)
        sampled.append(SampledFrame(time_s=pts, tracks=tracked))
    if clip.associations.keys() - histories.keys():
        raise ValueError("Association references an unobserved track fragment")
    return (
        PoseTrace(
            format="frigate-slip-trace-v1",
            clip_sha256=clip.clip_sha256,
            tracks=list(histories.values()),
        ),
        FallTrace(
            format="frigate-upload-fall-trace-v1",
            clip_sha256=clip.clip_sha256,
            sample_hz=5,
            frames=sampled,
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Extract local research traces to a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", action="store_true")
    parser.add_argument("--entry", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--device",
        default="CPU",
        help="CPU or the upload worker's ONNX device selector",
    )
    args = parser.parse_args(argv)
    if args.schema:
        print(json.dumps(ResearchClip.model_json_schema(), indent=2))
        return 0
    if not (args.entry and args.models and args.output):
        parser.error("--entry, --models and --output are required")
    clip = ResearchClip.model_validate_json(args.entry.read_bytes())
    root = args.entry.resolve().parent
    path = (root / clip.clip_file).resolve()
    if (
        not path.is_relative_to(root)
        or not path.is_file()
        or path.stat().st_size > 250 * 1024**2
    ):
        parser.error("Expected an upload-compatible file in the research dataset")
    if _sha(path) != clip.clip_sha256:
        parser.error("Clip checksum mismatch")
    if args.output.exists():
        parser.error("Output must be a new directory")
    tracker, estimator = _models(args.models, args.device)
    deadline = time.monotonic() + 900

    def check() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("Research clip decode timed out")

    with _frames(path, 5, check, pixels_required=True) as frames:
        slip, fall = extract(clip, frames, tracker, estimator)
    args.output.mkdir(mode=0o700)
    for name, trace in (("slip", slip), ("fall", fall)):
        target = args.output / f"{name}.json"
        target.write_text(trace.model_dump_json() + "\n")
        print(f"{_sha(target)}  {target.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
