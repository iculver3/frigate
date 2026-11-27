"""Independent COCO-17 temporal slip classifier; no fallback motion heuristic."""

import hashlib
import logging
from bisect import bisect_left
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Protocol, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .contracts import JOINT_NAMES, Assessment, PoseSample, Verdict

logger = logging.getLogger(__name__)

# Add a complete manifest digest only after independent slip accuracy, license
# and target-device review. A model supplier cannot authorize its own release.
APPROVED_MANIFESTS: Final[frozenset[str]] = frozenset()
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(min_length=1, max_length=256)]


class SlipWindowSpec(BaseModel):
    """Preprocessing shared by the offline trainer and the runtime classifier."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    frames: int = Field(ge=2, le=256)
    sample_hz: float = Field(ge=1, le=120)
    jitter_fraction: float = Field(ge=0, lt=0.5)
    min_joint_confidence: float = Field(gt=0, le=1)
    min_valid_joints: int = Field(ge=6, le=17)
    min_torso_px: float = Field(gt=0)

    @property
    def history_s(self) -> float:
        """History needed at this cadence, including first-frame tolerance."""
        return (self.frames - 1 + self.jitter_fraction) / self.sample_hz


class SlipModelSpec(SlipWindowSpec):
    """Local candidate manifest. Its digest pins thresholds and preprocessing too.

    Supply one self-contained ONNX with embedded weights, not external data
    files. Verify that property when reviewing the exact artifact for release.
    Input: float32 pose[1,T,17,4], COCO order, (x, y, confidence, valid).
    Origin is the first selected hip midpoint; unit is median torso length
    (distance between shoulder/hip midpoints). Masked channels are all zero.
    Output: float32 [1,1] slip evidence in [0,1], not a logit. If
    recovery_min is set, require [1,2] with a separately trained second
    score for visually observed recovery at the last selected timestamp.
    A positive applies at the last observed frame, not the window start.
    """

    format: Literal["frigate-slip-coco17-xycm-v1"]
    model_version: Identifier
    source: Identifier
    license: Identifier
    artifact_filename: Annotated[
        str, Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9._-]*\.onnx$")
    ]
    artifact_sha256: Digest
    split_manifest_sha256: Digest
    negative_max: float = Field(ge=0, lt=1)
    positive_min: float = Field(gt=0, le=1)
    recovery_min: float | None = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def check_thresholds(self) -> Self:
        """Require an unambiguous ordering of decision thresholds."""
        if self.negative_max >= self.positive_min:
            raise ValueError("negative_max must be below positive_min")
        return self


class SlipRunner(Protocol):
    """Subset shared by Frigate's native inference backends."""

    @property
    def device_name(self) -> str: ...

    def get_input_names(self) -> list[str]: ...

    def run(self, inputs: dict[str, Any]) -> Any: ...


RunnerFactory = Callable[[str, str, str], SlipRunner]


def _runner(path: str, device: str, model_type: str) -> SlipRunner:
    from frigate.detectors.detection_runners import get_optimized_runner

    return get_optimized_runner(path, device, model_type)


def _read_spec(path: Path) -> tuple[SlipModelSpec, str, Path]:
    data = path.read_bytes()
    spec = SlipModelSpec.model_validate_json(data)
    artifact = path.parent / spec.artifact_filename
    with artifact.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec.artifact_sha256:
        raise ValueError("Slip artifact checksum mismatch")
    return spec, hashlib.sha256(data).hexdigest(), artifact


def pose_tensor(
    window: Sequence[PoseSample], spec: SlipWindowSpec
) -> NDArray[np.float32] | None:
    """Encode one observed track at the model cadence without filling pose gaps."""
    if len(window) < spec.frames:
        return None
    times = [s.source_time_s for s in window]
    if (
        not np.isfinite(times).all()
        or any(b <= a for a, b in zip(times, times[1:]))
        or any(s.key != window[-1].key for s in window)
    ):
        return None

    # Select actual observations nearest the model's grid. Never interpolate
    # missing poses or manufacture a fast stream from a slow detect stream.
    selected: list[int] = []
    for i in range(spec.frames):
        target = times[-1] - (spec.frames - 1 - i) / spec.sample_hz
        j = bisect_left(times, target)
        if j and (j == len(times) or target - times[j - 1] <= times[j] - target):
            j -= 1
        if abs(times[j] - target) > spec.jitter_fraction / spec.sample_hz + 1e-8:
            return None
        if selected and j <= selected[-1]:
            return None
        selected.append(j)

    xy = np.asarray([window[i].joints_xy_px for i in selected], dtype=np.float64)
    if xy.shape != (spec.frames, len(JOINT_NAMES), 2):
        return None
    conf = np.asarray([window[i].confidences for i in selected], dtype=np.float64)
    valid = np.asarray([window[i].valid_mask for i in selected], dtype=np.bool_)
    valid &= (
        np.isfinite(xy).all(axis=-1) & (conf >= spec.min_joint_confidence) & (conf <= 1)
    )
    # Need stable body anchors and a visible knee and foot on the same side.
    if (
        not valid[:, [5, 6, 11, 12]].all()
        or not ((valid[:, 13] & valid[:, 15]) | (valid[:, 14] & valid[:, 16])).all()
        or (valid.sum(axis=1) < spec.min_valid_joints).any()
    ):
        return None
    hips = xy[:, 11:13].mean(axis=1)
    torso = np.linalg.norm(xy[:, 5:7].mean(axis=1) - hips, axis=-1)
    if not np.isfinite(torso).all() or (torso < spec.min_torso_px).any():
        return None
    features = np.zeros((1, spec.frames, len(JOINT_NAMES), 4), dtype=np.float32)
    features[0, :, :, :2][valid] = (xy[valid] - hips[0]) / np.median(torso)
    features[0, :, :, 2][valid] = conf[valid]
    features[0, :, :, 3] = valid
    return features if np.isfinite(features).all() else None


class CandidateSlipModel:
    """Verified model interface for offline evaluation, not a release decision."""

    def __init__(self, spec: SlipModelSpec, digest: str, runner: SlipRunner) -> None:
        self.spec = spec
        self.manifest_sha256 = digest
        self.runner = runner
        if runner.get_input_names() != ["pose"]:
            raise ValueError("Expected one slip input named pose")
        # Native runners do not all expose graph metadata. Verify the full
        # tensor interface at load, and validate every subsequent output.
        self.score_tensor(np.zeros((1, spec.frames, 17, 4), dtype=np.float32))

    @classmethod
    def load(
        cls, path: Path, *, device: str = "CPU", runner_factory: RunnerFactory = _runner
    ) -> Self:
        """Load the checksum-verified local ONNX without approving production use."""
        spec, digest, artifact = _read_spec(path)
        return cls(spec, digest, runner_factory(str(artifact), device, "slip_temporal"))

    def score_tensor(self, tensor: NDArray[np.float32]) -> tuple[float, float | None]:
        """Score a preprocessed window and verify the model output contract."""
        outputs = self.runner.run({"pose": tensor})
        if not isinstance(outputs, (tuple, list)) or len(outputs) != 1:
            raise ValueError("Expected one slip output")
        out = np.asarray(outputs[0])
        width = 1 if self.spec.recovery_min is None else 2
        if (
            out.shape != (1, width)
            or out.dtype != np.float32
            or not ((0 <= out) & (out <= 1)).all()
        ):
            raise ValueError("Invalid slip evidence tensor")
        return float(out[0, 0]), float(out[0, 1]) if width == 2 else None

    def evaluate_window(self, window: Sequence[PoseSample]) -> Assessment:
        """Evaluate a candidate; only the release wrapper implements classifier.score."""
        version = self.spec.model_version
        tensor = pose_tensor(window, self.spec)
        if tensor is None:
            return Assessment(
                action="possible_slip",
                verdict="insufficient_evidence",
                model_version=version,
            )
        score, recovery = self.score_tensor(tensor)
        verdict: Verdict = "insufficient_evidence"
        if score >= self.spec.positive_min:
            verdict = "positive"
        elif score <= self.spec.negative_max:
            verdict = "negative"
        observed_recovery = (
            recovery is not None
            and self.spec.recovery_min is not None
            and recovery >= self.spec.recovery_min
        )
        return Assessment(
            action="possible_slip",
            verdict=verdict,
            model_version=version,
            evidence_score=score,
            onset_s=window[-1].source_time_s if verdict == "positive" else None,
            recovery_s=window[-1].source_time_s if observed_recovery else None,
        )


class SlipClassifier:
    """Production TemporalClassifier; absence of validated weights is not negative."""

    def __init__(self) -> None:
        self._model: CandidateSlipModel | None = None
        self._status = Assessment(
            action="possible_slip", model_version=None, verdict="unavailable"
        )

    @classmethod
    def load(
        cls,
        manifest_path: Path | str | None = None,
        *,
        device: str = "AUTO",
        runner_factory: RunnerFactory = _runner,
    ) -> Self:
        """Load only a release-approved local model, preserving fail-closed status."""
        classifier = cls()
        if manifest_path is None:
            return classifier
        try:
            spec, digest, artifact = _read_spec(Path(manifest_path))
            if digest not in APPROVED_MANIFESTS:
                classifier._status = Assessment(
                    action="possible_slip",
                    verdict="unvalidated",
                    model_version=spec.model_version,
                )
                return classifier
            classifier._model = CandidateSlipModel(
                spec, digest, runner_factory(str(artifact), device, "slip_temporal")
            )
            classifier._status = Assessment(
                action="possible_slip",
                verdict="unavailable",
                model_version=spec.model_version,
            )
        except Exception:
            # Each native backend raises different load errors. Contain failures
            # at this optional inference boundary rather than stop the worker.
            logger.exception("Failed to load slip classifier")
        return classifier

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        """Score an eligible track window or return an explicit unavailable state."""
        if self._model is not None:
            try:
                return self._model.evaluate_window(window)
            except Exception:
                logger.exception("Slip classifier failed; disabling until reload")
                self._model = None
        return self._status
