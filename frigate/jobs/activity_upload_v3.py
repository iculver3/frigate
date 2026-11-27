"""Upload-only adapter for the immutable experimental v3 model bundle."""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from frigate.data_processing.common.fall_detection.contracts import (
    Activity,
    Assessment,
    PoseSample,
)

BUNDLE = Path("/opt/frigate/upload_activity_v3")
FALL_SHA = "79ea560d6034cabf6a3cf5133a937d37f33d2feaf8d63b7474cab1aa0bb3bc41"
SLIP_MANIFEST_SHA = "12172c2bcff3c170fd24ee29034efe4ffa42f8885809d973a15b0b29ff62b728"


@dataclass(frozen=True)
class ExperimentalClassifier:
    """Keep research scores out of live sources and identify them on the wire."""

    action: Activity
    version: str
    evaluate: Callable[[Sequence[PoseSample]], Assessment]

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        """Return the candidate verdict for one observed upload track."""
        if not window or any(
            p.source_kind != "upload" or p.key != window[-1].key for p in window
        ):
            return Assessment(
                action=self.action,
                model_version=self.version,
                verdict="insufficient_evidence",
            )
        a = self.evaluate(window)
        return Assessment(
            action=self.action,
            model_version=self.version,
            verdict=a.verdict,
            evidence_score=a.evidence_score,
            onset_s=a.onset_s,
            recovery_s=a.recovery_s,
        )


def load_upload_classifiers(
    device: str,
) -> tuple[ExperimentalClassifier, ExperimentalClassifier]:
    """Load image-bundled weights only; do not change the live approval gate."""
    manifest = BUNDLE / "slip/model.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != SLIP_MANIFEST_SHA:
        raise ValueError("Unexpected upload slip manifest")
    # This optional, fixed module is shipped with the model in the v3 app image.
    # Its loader checks the weights and all implementation digests.
    scorer = import_module("upload_activity_v3.fall.scorer")
    fall = scorer.Candidate.load(BUNDLE / "fall/model.json", FALL_SHA)
    slip_runtime = import_module("research_runtime.slip")
    slip = slip_runtime.CandidateSlipModel.load(manifest, device=device)
    if slip.runner.device_name not in ("CUDA", "TensorRT"):
        raise ValueError("Upload slip classifier requires a GPU")
    return (
        ExperimentalClassifier(
            "possible_fall", f"experimental/{fall.version}", fall.score
        ),
        ExperimentalClassifier(
            "possible_slip",
            f"experimental/{slip.spec.model_version}",
            slip.evaluate_window,
        ),
    )
