"""Opt-in live fall decisions, separate from the default and upload scorers."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from .contracts import Assessment, PoseSample
from .temporal import MODEL_VERSION, FallClassifier

LIVE_FALL_VERSION = f"experimental/live/{MODEL_VERSION}"


@dataclass(frozen=True, slots=True)
class ExperimentalLiveFallClassifier:
    """Evaluate geometry on a single live track managed by the activity engine."""

    classifier: FallClassifier = FallClassifier()

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        """Keep measured evidence and recovery times, never accept upload windows."""
        if (
            not window
            or window[0].source_kind != "live"
            or any(p.key != window[0].key for p in window)
        ):
            return Assessment(
                action="possible_fall",
                verdict="insufficient_evidence",
                model_version=LIVE_FALL_VERSION,
            )
        return replace(
            self.classifier.evaluate(window), model_version=LIVE_FALL_VERSION
        )
