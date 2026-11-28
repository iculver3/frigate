"""Estimate COCO-17 poses on owned RGB crops and associate one to a track."""

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from .contracts import Affine, Box, Point, PoseSample, TrackSample

if TYPE_CHECKING:
    import onnxruntime as ort

MODEL_MANIFEST = Path(__file__).with_name("pose_model.json")
INPUT_SIZE = 640


class PoseRunner(Protocol):
    """The subset of Frigate's model runner used by the pinned ONNX graph."""

    @property
    def device_name(self) -> str: ...

    def run(self, input: dict[str, NDArray[np.float32]]) -> object: ...


def _iou(left: Box, right: Box) -> float:
    x0, y0, x1, y1 = left
    a, b, c, d = right
    intersection = max(0.0, min(x1, c) - max(x0, a)) * max(0.0, min(y1, d) - max(y0, b))
    union = (x1 - x0) * (y1 - y0) + (c - a) * (d - b) - intersection
    return intersection / union if union > 0 else 0.0


def _transform(x: float, y: float, matrix: Affine) -> Point:
    a, b, c, d, e, f = matrix
    return (a * x + b * y + c, d * x + e * y + f)


class RtmoPoseEstimator:
    """Stateless estimator for the pinned RTMO-s export; no pixels are retained."""

    def __init__(self, runner: PoseRunner, *, min_confidence: float = 0.3) -> None:
        if not 0 < min_confidence <= 1:
            raise ValueError("min_confidence must be in (0, 1]")
        self.runner = runner
        self.min_confidence = min_confidence

    def estimate(self, sample: TrackSample) -> PoseSample | None:
        """Return the unique well-associated candidate or abstain on ambiguity."""
        image = sample.crop
        a, b, _, d, e, _ = sample.crop_to_frame_transform
        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or not np.isfinite(
                (*sample.box_xyxy_px, *sample.crop_to_frame_transform)
            ).all()
            or a * e == b * d
        ):
            return None
        h, w = image.shape[:2]
        x0, y0, x1, y1 = sample.box_xyxy_px
        if min(h, w) <= 0 or x1 <= x0 or y1 <= y0:
            return None
        scale = INPUT_SIZE / max(h, w)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
        canvas[:rh, :rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
        outputs = self.runner.run({"input": tensor})
        if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
            raise ValueError("Expected RTMO dets and keypoints tensors")
        boxes, joints = (np.asarray(v) for v in outputs)
        if (
            boxes.ndim != 3
            or boxes.shape[0] != 1
            or boxes.shape[2] != 5
            or joints.shape != (1, boxes.shape[1], 17, 3)
        ):
            raise ValueError("Unexpected RTMO output dimensions")

        def frame(x: float, y: float) -> Point:
            # Use the actual rounded resize dimensions, including for odd crops.
            return _transform(
                float(x) * w / rw, float(y) * h / rh, sample.crop_to_frame_transform
            )

        matches = []
        for i, (left, top, right, bottom, confidence) in enumerate(boxes[0]):
            if (
                not 0.3 <= confidence <= 1
                or not np.isfinite((left, top, right, bottom)).all()
            ):
                continue
            # Ignore model padding; all four corners matter for a rotated affine.
            left, right = max(0, left), min(rw, right)
            top, bottom = max(0, top), min(rh, bottom)
            if right <= left or bottom <= top:
                continue
            xs, ys = zip(*(frame(x, y) for x in (left, right) for y in (top, bottom)))
            overlap = _iou((min(xs), min(ys), max(xs), max(ys)), sample.box_xyxy_px)
            matches.append((overlap, i))
        matches.sort(reverse=True)
        if (
            not matches
            or matches[0][0] < 0.35
            or (len(matches) > 1 and matches[0][0] - matches[1][0] < 0.20)
        ):
            return None

        points, scores, mask = [], [], []
        for x, y, score in joints[0, matches[0][1]]:
            valid = bool(
                0 <= x < rw and 0 <= y < rh and self.min_confidence <= score <= 1
            )
            points.append(frame(x, y) if valid else (0.0, 0.0))
            scores.append(
                float(score) if math.isfinite(score) and 0 <= score <= 1 else 0.0
            )
            mask.append(valid)
        # Box overlap alone is weak evidence when a second person occludes
        # the target. Require visible track-local torso anchors as well.
        if (
            sum(
                mask[i] and x0 <= points[i][0] < x1 and y0 <= points[i][1] < y1
                for i in (5, 6, 11, 12)
            )
            < 2
        ):
            return None
        return PoseSample(
            source_kind=sample.source_kind,
            source_id=sample.source_id,
            track_id=sample.track_id,
            source_time_s=sample.source_time_s,
            joints_xy_px=tuple(points),
            confidences=tuple(scores),
            valid_mask=tuple(mask),
        )


def load_pose_estimator(
    model_path: str | Path, device: str = "AUTO", *, min_confidence: float = 0.3
) -> RtmoPoseEstimator:
    """Load verified bytes using Frigate's ORT provider selection and runner."""
    estimator, _ = _load(model_path, device, min_confidence)
    return estimator


def verified_pose_bytes(model_path: str | Path) -> bytes:
    """Read and verify the pinned artifact without starting an inference session."""
    path = Path(model_path)
    manifest = json.loads(MODEL_MANIFEST.read_text())
    if not path.is_file() or path.stat().st_size != manifest["size_bytes"]:
        raise ValueError("Pinned RTMO-s artifact missing or wrong size")
    with path.open("rb") as model:
        data = model.read(manifest["size_bytes"] + 1)
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("RTMO-s artifact checksum mismatch")
    return data


def _load(
    model_path: str | Path,
    device: str,
    min_confidence: float,
    profile_prefix: str | None = None,
) -> tuple[RtmoPoseEstimator, "ort.InferenceSession"]:
    path = Path(model_path)
    data = verified_pose_bytes(path)

    import onnxruntime as ort

    from frigate.detectors.detection_runners import (
        ONNXModelRunner,
        record_loaded_device,
    )
    from frigate.util.model import get_ort_providers

    # The graph contains NMS and data-dependent output shapes: these cannot
    # use get_optimized_runner's static CUDA graph capture/IOBinding path.
    providers, options = get_ort_providers(force_cpu=device == "CPU", device=device)
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = session_options.inter_op_num_threads = 1
    session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if profile_prefix is not None:
        session_options.enable_profiling = True
        session_options.profile_file_prefix = profile_prefix
    session = ort.InferenceSession(
        data,
        sess_options=session_options,
        providers=providers,
        provider_options=options,
    )
    # Do not silently retry a failed GPU inference on CPU at run time.
    session.disable_fallback()
    runner = ONNXModelRunner(session)
    record_loaded_device(str(path), "rtmo-s-pose", runner.device_name)
    return RtmoPoseEstimator(runner, min_confidence=min_confidence), session
