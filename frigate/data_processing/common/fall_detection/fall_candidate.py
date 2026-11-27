"""Offline fall candidate fitted to permissioned, clip-level research labels.

Use ``--schema`` for the frozen recipe. ``--fit RECIPE --sha256 LOCK --output
WEIGHTS`` reads only dev-fit traces. ``--check RECIPE --sha256 LOCK --weights
WEIGHTS --weights-sha256 DIGEST`` replays dev-check clips. No uploads, automatic
release, event-level accuracy or inferred ground-truth timestamps.
"""

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import engine, fall_evaluation, temporal
from .contracts import Assessment, PoseSample, Verdict
from .fall_evaluation import FallEvent, FallTrace, _replay
from .slip import Digest, Identifier
from .temporal import body

VERSION = "fall-pose-linear-v1"
FEATURES = (
    "hip_descent",
    "shoulder_descent",
    "hip_down_speed",
    "shoulder_down_speed",
    "tilt",
    "tilt_increase",
    "rotation_speed",
    "lower_leg_level",
    "leg_level_increase",
    "torso_foreshortening",
    "hip_lateral_speed",
    "descent_with_tilt",
    "descent_with_level_legs",
    "hip_speed_with_tilt",
    "hip_and_shoulder_drop",
)


class _Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class Bag(_Schema):
    """Use only publisher-level activities, never fabricate event or track labels."""

    id: Identifier
    source: Identifier
    license: Identifier
    citation: Identifier
    subject: Identifier | None
    source_label: Identifier
    category: Identifier
    fall: bool
    duration_s: float = Field(gt=0, le=600)
    split: Literal["dev-fit", "dev-check"]
    clip_sha256: Digest
    trace_file: str = Field(min_length=1)
    trace_sha256: Digest


class Recipe(_Schema):
    """All clips, trace checksums, operating point and solver settings precede fit."""

    format: Literal["permissioned-development-fall-bags-v1"]
    attribution: list[str] = Field(min_length=1)
    threshold: float = Field(gt=0, lt=1)
    regularization_c: float = Field(gt=0)
    rounds: int = Field(ge=1, le=100)
    bags: list[Bag] = Field(min_length=2)


class Weights(_Schema):
    """Small, self-contained, non-executable JSON checkpoint."""

    format: Literal["fall-pose-linear-v1"]
    recipe_sha256: Digest
    implementation_sha256: Digest
    coefficients: Annotated[
        list[float], Field(min_length=len(FEATURES), max_length=len(FEATURES))
    ]
    intercept: float
    threshold: float = Field(gt=0, lt=1)


@dataclass(frozen=True)
class _Posture:
    t: float
    hx: float
    hy: float
    sy: float
    size: float
    tilt: float
    level: float


def _posture(p: PoseSample) -> _Posture | None:
    def center(j: int) -> tuple[float, float] | None:
        pts = [
            p.joints_xy_px[i]
            for i in (j, j + 1)
            if p.valid_mask[i]
            and 0.3 <= p.confidences[i] <= 1
            and all(map(math.isfinite, p.joints_xy_px[i]))
        ]
        return (
            (sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))
            if pts
            else None
        )

    hip, shoulder = center(11), center(5)
    if not hip or not shoulder:
        return None
    dx, dy = hip[0] - shoulder[0], hip[1] - shoulder[1]
    size = math.hypot(dx, dy)
    if size < 4:
        return None
    # Knees are frequently visible even if the uploaded crop cuts off the feet.
    knee, ankle = center(13), center(15)
    leg = ankle or knee
    span = (leg[1] - hip[1]) / size if leg else 0.0
    level = max(0.0, 1 - abs(span) / (1.5 if ankle else 0.8)) if leg else 0.0
    return _Posture(p.source_time_s, *hip, shoulder[1], size, abs(dx) / size, level)


def _features(window: Sequence[PoseSample]) -> tuple[list[float], np.ndarray] | None:
    if len(window) < 3 or window[-1].source_kind != "upload":
        return None
    now = window[-1].source_time_s
    poses: list[_Posture] = []
    for p in reversed(window):
        if (
            p.key != window[-1].key
            or now - p.source_time_s > 1.8
            or (poses and not 0 < poses[-1].t - p.source_time_s <= 0.55)
        ):
            break
        q = _posture(p)
        if q is None:
            break
        poses.append(q)
    if len(poses) < 3:
        return None
    end, before = poses[:2]
    rows, onsets = [], []
    for start in poses[2:]:
        dt = end.t - start.t
        if dt < 0.34:
            continue
        # Two observed end frames reduce one-frame pose spikes. Torso scaling
        # and unsigned lateral motion make the features independent of image size
        # and horizontal reflection. The onset is a candidate anchor, not a label.
        size = max(start.size, (end.size + before.size) / 2)
        hip = ((end.hy + before.hy) / 2 - start.hy) / size
        shoulder = ((end.sy + before.sy) / 2 - start.sy) / size
        tilt = (end.tilt + before.tilt) / 2
        level = (end.level + before.level) / 2
        turn = tilt - start.tilt
        rows.append(
            (
                hip,
                shoulder,
                hip / dt,
                shoulder / dt,
                tilt,
                turn,
                turn / dt,
                level,
                level - start.level,
                1 - (end.size + before.size) / (2 * start.size),
                abs((end.hx + before.hx) / 2 - start.hx) / size / dt,
                hip * tilt,
                hip * level,
                hip * tilt / dt,
                min(hip, shoulder),
            )
        )
        onsets.append(start.t)
    return (onsets, np.clip(rows, -4, 4)) if rows else None


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verified(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return raw


class FallCandidate:
    """Temporal classifier for offline upload rehearsal only. No release wrapper."""

    def __init__(self, weights: Weights) -> None:
        self.weights = weights
        self.coef = np.asarray(weights.coefficients)

    @classmethod
    def load(cls, path: Path, sha256: str) -> "FallCandidate":
        """Load the exact separately pinned checkpoint, not a Python pickle."""
        weights = Weights.model_validate_json(_verified(path, sha256))
        if weights.implementation_sha256 != _digest(Path(__file__)):
            raise ValueError("Weights for another feature implementation")
        return cls(weights)

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        """Return learned evidence only on contiguous, same-track upload geometry."""
        version = f"{VERSION}:{self.weights.recipe_sha256[:12]}"
        data = _features(window)
        if data is None:
            return Assessment(
                action="possible_fall",
                verdict="insufficient_evidence",
                model_version=version,
            )
        times, rows = data
        margins = rows @ self.coef + self.weights.intercept
        best = int(np.argmax(margins))
        score = 1 / (1 + math.exp(-float(np.clip(margins[best], -80, 80))))
        verdict: Verdict = "positive" if score >= self.weights.threshold else "negative"
        # Recovery requires continuous visible standing, never a mere low score.
        upright_since = window[-1].source_time_s
        if verdict == "negative":
            for sample in reversed(window):
                geom = body(sample)
                if geom is None or geom.posture != "upright":
                    break
                upright_since = sample.source_time_s
        now = window[-1].source_time_s
        return Assessment(
            action="possible_fall",
            verdict=verdict,
            model_version=version,
            evidence_score=score,
            onset_s=times[best] if verdict == "positive" else None,
            recovery_s=now if now - upright_since >= 0.6 else None,
        )


class _Collector:
    def __init__(self) -> None:
        self.parts: list[np.ndarray] = []

    def score(self, window: Sequence[PoseSample]) -> Assessment:
        data = _features(window)
        if data:
            self.parts.append(data[1])
        return Assessment(
            action="possible_fall",
            verdict="negative" if data else "insufficient_evidence",
            model_version=VERSION,
        )


@dataclass(frozen=True)
class _Settings:
    max_gap_s: float = 0.75
    history_s: float = 4.0
    cooldown_s: float = 3.0


def _recipe(path: Path, lock: str) -> Recipe:
    recipe = Recipe.model_validate_json(_verified(path, lock))
    for attr in ("id", "clip_sha256", "trace_sha256"):
        values = [getattr(bag, attr) for bag in recipe.bags]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate training/control {attr}")
    if {b.fall for b in recipe.bags if b.split == "dev-fit"} != {False, True}:
        raise ValueError("Both development training classes required")
    if any(not b.license.strip() or not b.citation.strip() for b in recipe.bags):
        raise ValueError("Every research clip needs usage rights and citation")
    return recipe


@dataclass(frozen=True)
class _ResearchClip:
    id: str
    clip_sha256: str
    duration_s: float
    people: list[str]
    events: tuple[FallEvent, ...] = ()


def _load(root: Path, bag: Bag) -> tuple[_ResearchClip, FallTrace]:
    path = (root / bag.trace_file).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Trace outside permissioned recipe directory")
    trace = FallTrace.model_validate_json(_verified(path, bag.trace_sha256))
    clip = _ResearchClip(
        id=bag.id,
        clip_sha256=bag.clip_sha256,
        duration_s=bag.duration_s,
        people=sorted(
            {
                s.person_id
                for f in trace.frames
                for s in f.tracks.values()
                if s.person_id is not None
            }
        ),
    )
    return clip, trace


def fit(path: Path, lock: str, output: Path) -> dict[str, Any]:
    """Fit class/source-balanced multiple-instance logistic regression on dev-fit only."""
    from sklearn.linear_model import LogisticRegression

    recipe = _recipe(path, lock)
    bags: list[tuple[Bag, np.ndarray]] = []
    omitted = []
    for bag in recipe.bags:
        if bag.split == "dev-fit":
            collector = _Collector()
            _replay(_Settings(), *_load(path.parent, bag), classifier=collector)
            if collector.parts:
                bags.append((bag, np.vstack(collector.parts)))
            else:
                omitted.append(bag.id)
    if {b.fall for b, _ in bags} != {False, True}:
        raise ValueError("No usable training evidence for both classes")
    strata = Counter((b.fall, b.source) for b, _ in bags)
    n_sources = Counter(p for p, _ in strata)
    # Initialize latent instances by coincident hip/shoulder descent. Optimize
    # on the highest-scoring temporal anchor per positive clip; hard negatives
    # accumulate across iterations. No per-window pseudo timestamps are labels.
    w = np.zeros(len(FEATURES))
    w[-1] = 1
    hard: dict[str, set[int]] = {b.id: set() for b, _ in bags}
    for _ in range(recipe.rounds):
        xs: list[np.ndarray] = []
        ys: list[bool] = []
        weights: list[float] = []
        for b, rows in bags:
            idx = int(np.argmax(rows @ w))
            hard[b.id].add(idx)
            selected = [idx] if b.fall else sorted(hard[b.id])
            group_weight = len(bags) / (
                2 * n_sources[b.fall] * strata[b.fall, b.source]
            )
            xs.extend(rows[selected])
            ys.extend([b.fall] * len(selected))
            weights.extend([group_weight / len(selected)] * len(selected))
        lr = LogisticRegression(
            C=recipe.regularization_c, solver="lbfgs", max_iter=1000, random_state=17
        ).fit(xs, ys, sample_weight=weights)
        w = lr.coef_[0]
    model = Weights(
        format="fall-pose-linear-v1",
        recipe_sha256=lock,
        implementation_sha256=_digest(Path(__file__)),
        coefficients=w.tolist(),
        intercept=float(lr.intercept_[0]),
        threshold=recipe.threshold,
    )
    with output.open("x") as stream:
        stream.write(model.model_dump_json(indent=2) + "\n")
    return {
        "weights_sha256": _digest(output),
        "python": platform.python_version(),
        "replay_modules_sha256": {
            path.name: _digest(path)
            for path in (
                Path(fall_evaluation.__file__),
                Path(temporal.__file__),
                Path(engine.__file__),
            )
        },
        "libraries": {
            k: version(k) for k in ("numpy", "scipy", "scikit-learn", "pydantic")
        },
        "recipe_sha256": lock,
        "usable_dev_fit_clips": len(bags),
        "unusable_dev_fit_clips": omitted,
        "features": FEATURES,
        "status": "development_candidate_only",
    }


def check(path: Path, lock: str, weights: Path, weights_sha256: str) -> dict[str, Any]:
    """Compare with current shadow geometry on dev-check clips, retaining abstentions."""
    recipe = _recipe(path, lock)
    candidate = FallCandidate.load(weights, weights_sha256)
    if candidate.weights.recipe_sha256 != lock:
        raise ValueError("Candidate not fitted to this locked recipe")
    clips = []
    totals: dict[str, Counter[str]] = {"learned": Counter(), "geometry": Counter()}
    for b in recipe.bags:
        if b.split != "dev-check":
            continue
        clip, trace = _load(path.parent, b)
        row: dict[str, Any] = {
            "id": b.id,
            "subject": b.subject,
            "fall": b.fall,
            "source": b.source,
            "category": b.category,
            "source_label": b.source_label,
        }
        for name, model in (("learned", candidate), ("geometry", None)):
            alerts, coverage, _ = _replay(_Settings(), clip, trace, classifier=model)
            scorable = coverage["positive"] + coverage["negative"] > 0
            if b.fall:
                outcome = "tp" if alerts else "fn"
            elif alerts:
                outcome = "fp"
            else:
                outcome = "tn" if scorable else "unobservable_negative"
            totals[name][outcome] += 1
            totals[name]["clips_without_scorable_window"] += not scorable
            row[name] = {
                "clip_outcome": outcome,
                "scorable": scorable,
                "alerts": [asdict(a) for a in alerts],
                "coverage": dict(coverage),
            }
        clips.append(row)
    if not clips:
        raise ValueError("No dev-check clips")
    return {
        "status": "development_controls_only",
        "weights_sha256": weights_sha256,
        "recipe_sha256": lock,
        "clips": clips,
        "counts": totals,
        "limitations": "Clip labels only. No validated onset, person association, delay, exposure, or release decision.",
    }


def main() -> int:
    """Fit from a frozen permissioned development recipe or rehearse its controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--schema", action="store_true")
    modes.add_argument("--fit", type=Path)
    modes.add_argument("--check", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--weights-sha256")
    args = parser.parse_args()
    if args.schema:
        report = Recipe.model_json_schema()
    elif args.fit and args.sha256 and args.output:
        report = fit(args.fit, args.sha256, args.output)
    elif args.check and args.sha256 and args.weights and args.weights_sha256:
        report = check(args.check, args.sha256, args.weights, args.weights_sha256)
    else:
        parser.error("Supply the frozen recipe and exact output or input weights")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
