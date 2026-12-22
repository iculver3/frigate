"""Source-time fall evidence on a single contiguous COCO-17 pose window."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .contracts import Assessment, PoseSample, Verdict

MODEL_VERSION = "rtmo-s:1cd6a351/fall-geometry-v1"
Posture = Literal["unknown", "upright", "transitioning", "down"]


@dataclass(frozen=True, slots=True)
class Body:
    """Full-frame torso and feet geometry for one observed instant."""

    time: float
    posture: Posture
    hip_y: float
    center_y: float
    torso_length: float
    vertical: float


def body(pose: PoseSample) -> Body | None:
    """Estimate torso posture and require an extended leg to establish standing."""
    indices = (5, 6, 11, 12, 15, 16)
    if any(
        not pose.valid_mask[i]
        or not 0 < pose.confidences[i] <= 1
        or not all(map(math.isfinite, pose.joints_xy_px[i]))
        for i in indices
    ):
        return None

    def midpoint(i: int) -> tuple[float, float]:
        (ax, ay), (bx, by) = pose.joints_xy_px[i : i + 2]
        return (ax + bx) / 2, (ay + by) / 2

    sx, sy = midpoint(5)
    hx, hy = midpoint(11)
    _, ay = midpoint(15)
    length = math.hypot(hx - sx, hy - sy)
    if length < 4:
        return None
    vertical = (hy - sy) / length

    def extended_leg(side: int) -> bool:
        knee = 13 + side
        if not pose.valid_mask[knee] or not 0 < pose.confidences[knee] <= 1:
            return False
        x, y = pose.joints_xy_px[knee]
        hip, ankle = pose.joints_xy_px[11 + side], pose.joints_xy_px[15 + side]
        thigh, calf = (x - hip[0], y - hip[1]), (ankle[0] - x, ankle[1] - y)
        norm = math.hypot(*thigh) * math.hypot(*calf)
        # A seated person can have shoulders stacked over hips and both feet
        # well below them; that alone must not close an active fall incident.
        return (
            min(thigh[1], calf[1]) > 0.4 * length
            and norm > 0
            and (thigh[0] * calf[0] + thigh[1] * calf[1]) / norm >= 0.72
        )

    # A horizontal torso with legs still extending to the floor is a bend.
    posture: Posture = "transitioning"
    if (
        vertical >= 0.82
        and ay - hy >= 0.8 * length
        and any(extended_leg(i) for i in (0, 1))
    ):
        posture = "upright"
    elif (
        abs(vertical) <= 0.46
        and max(abs(pose.joints_xy_px[i][1] - hy) for i in (15, 16)) <= 0.7 * length
    ):
        posture = "down"
    return Body(pose.source_time_s, posture, hy, (hy + sy) / 2, length, vertical)


@dataclass(frozen=True, slots=True)
class FallClassifier:
    """Unvalidated geometry heuristic; evaluate() is for isolated scoring only."""

    transition_s: float = 1.0
    down_hold_s: float = 0.6
    upright_hold_s: float = 0.3
    recovery_hold_s: float = 0.6

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(v) and v > 0
            for v in (
                self.transition_s,
                self.down_hold_s,
                self.upright_hold_s,
                self.recovery_hold_s,
            )
        ):
            raise ValueError("Temporal windows must be finite and positive")

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        """Report coverage and validation state without producing production alerts."""
        candidate = self.evaluate(window)
        if candidate.verdict == "insufficient_evidence":
            return candidate
        return Assessment(
            action="possible_fall", verdict="unvalidated", model_version=MODEL_VERSION
        )

    def evaluate(self, window: Sequence[PoseSample]) -> Assessment:
        """Evaluate an uninterrupted window in shadow tests; scores are not probabilities."""

        def assess(
            verdict: Verdict,
            *,
            onset: float | None = None,
            score: float | None = None,
            recovery: float | None = None,
        ) -> Assessment:
            return Assessment(
                action="possible_fall",
                verdict=verdict,
                model_version=MODEL_VERSION,
                onset_s=onset,
                evidence_score=score,
                recovery_s=recovery,
            )

        # Work only with the visible suffix: do not join evidence across occlusion.
        frames: list[Body] = []
        for pose in reversed(window):
            geometry = body(pose)
            if geometry is None:
                break
            frames.append(geometry)
        frames.reverse()
        if len(frames) < 2:
            return assess("insufficient_evidence")
        now = frames[-1]
        start = len(frames) - 1
        while start > 0 and frames[start - 1].posture == now.posture:
            start -= 1
        held = now.time - frames[start].time
        if now.posture == "upright" and held >= self.upright_hold_s:
            return assess(
                "negative",
                recovery=now.time
                if held >= self.recovery_hold_s and len(frames) - start >= 3
                else None,
            )
        if now.posture != "down" or held < self.down_hold_s or len(frames) - start < 3:
            return assess("insufficient_evidence")

        landed = frames[start]
        j = start - 1
        while j >= 0 and frames[j].posture == "transitioning":
            j -= 1
        # Require an intermediate observed pose, not merely a change in tracking box.
        if j < 0 or j == start - 1 or frames[j].posture != "upright":
            return assess("insufficient_evidence")
        standing = frames[j]
        if not any(
            abs(frame.vertical) < standing.vertical - 0.1
            and standing.center_y < frame.center_y < landed.center_y
            for frame in frames[j + 1 : start]
        ):
            return assess("insufficient_evidence")
        i = j
        while i > 0 and frames[i - 1].posture == "upright":
            i -= 1
        dt = landed.time - standing.time
        if (
            standing.time - frames[i].time < self.upright_hold_s
            or not 0 < dt <= self.transition_s
        ):
            return assess("insufficient_evidence")

        drop = (landed.center_y - standing.center_y) / standing.torso_length
        hip_drop = (landed.hip_y - standing.hip_y) / standing.torso_length
        if drop < 1 or hip_drop < 0.45 or drop / dt < 1.25:
            return assess("insufficient_evidence")
        return assess("positive", onset=standing.time, score=min(1.0, drop / 2))


@dataclass(frozen=True, slots=True)
class UploadShadowFallClassifier:
    """Opt-in upload analysis: candidate evidence is not a validated fall verdict."""

    classifier: FallClassifier = FallClassifier()

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        """Expose only candidate onset/strength, never a positive or recovery."""
        gated = Assessment(
            action="possible_fall", verdict="unvalidated", model_version=MODEL_VERSION
        )
        if not window or any(
            p.source_kind != "upload" or p.key != window[0].key for p in window
        ):
            return gated
        candidate = self.classifier.evaluate(window)
        if candidate.verdict == "insufficient_evidence":
            return candidate
        if candidate.verdict == "positive":
            return Assessment(
                action="possible_fall",
                verdict="unvalidated",
                model_version=candidate.model_version,
                onset_s=candidate.onset_s,
                evidence_score=candidate.evidence_score,
            )
        return gated
