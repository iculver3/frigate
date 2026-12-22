"""Train a slip candidate offline from permissioned, annotated 5 FPS pose traces.

Use --schema for the recipe format. Pin the original split file's SHA-256 in
the recipe before training. The split and trace schemas are available from
slip_evaluation. Training never reads held-out trace files or approves weights.
"""

import argparse
import hashlib
import json
import math
import platform
import shutil
from collections import Counter
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .slip import (
    CandidateSlipModel,
    Digest,
    Identifier,
    SlipModelSpec,
    SlipWindowSpec,
    pose_tensor,
)
from .slip_evaluation import (
    POSITIVES,
    REQUIRED_LABELS,
    LabelEvent,
    SplitManifest,
    load_trace,
    track_windows,
)


class DataSource(BaseModel):
    """Document the grant and attribution covering each input clip."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    citation: Identifier
    license: Identifier
    attribution: str = Field(min_length=1)
    clip_ids: list[Identifier] = Field(min_length=1)


class TrainingRecipe(BaseModel):
    """Frozen inputs and hyperparameters for the 5 FPS upload classifier."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    split_sha256: Digest
    sources: list[DataSource] = Field(min_length=1)
    weights_license: Identifier
    seed: int = Field(default=17, ge=0, lt=2**32)
    frames: int = Field(default=6, ge=2, le=128)
    epochs: int = Field(default=40, ge=1, le=1000)
    hidden_units: int = Field(default=32, ge=1, le=256)
    sample_hz: Literal[5] = 5


def _label(events: Sequence[LabelEvent], start: float, end: float) -> str | None:
    # Train the decision at the last observed instant, not every frame in a
    # clip containing a slip. Ignore a window touching an ambiguous annotation
    # or bridging events, including the tail of a slip after it ended.
    overlap = [e for e in events if e.onset_s <= end and start < e.end_s]
    if not overlap:
        return "background"
    if len(overlap) != 1 or overlap[0].label == "ambiguous" or end >= overlap[0].end_s:
        return None
    return overlap[0].label


def _examples(
    root: Path,
    split: SplitManifest,
    partition: Literal["train", "tune"],
    spec: SlipWindowSpec,
) -> tuple[np.ndarray, np.ndarray, Counter[str]]:
    rows: list[np.ndarray] = []
    labels: list[bool] = []
    counts: Counter[str] = Counter()
    for clip in split.clips:
        if clip.split != partition:
            continue
        for track in load_trace(root, clip).tracks:
            if track.person_id is None:
                continue
            events = [e for e in clip.events if e.person_id == track.person_id]
            previous_bucket = -1
            for t, window in track_windows(split, clip, track):
                bucket = math.floor((t + 1e-8) * spec.sample_hz)
                if bucket <= previous_bucket:
                    raise ValueError(
                        f"{partition}: expected one sample per 5 Hz bucket"
                    )
                previous_bucket = bucket
                tensor = pose_tensor(window, spec)
                if tensor is None:
                    continue
                label = _label(events, t - spec.history_s, t)
                if label is None:
                    continue
                counts[label] += 1
                rows.append(tensor.ravel())
                labels.append(label in POSITIVES)
    if missing := REQUIRED_LABELS - counts.keys():
        raise ValueError(
            f"{partition}: no usable windows for {', '.join(sorted(missing))}"
        )
    return np.stack(rows), np.array(labels, dtype=np.int32), counts


def _fit(
    train_x: np.ndarray,
    train_y: np.ndarray,
    tune_x: np.ndarray,
    tune_y: np.ndarray,
    recipe: TrainingRecipe,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, int]:
    from sklearn.neural_network import MLPClassifier
    from sklearn.utils.class_weight import compute_sample_weight

    # Each neuron sees the whole ordered window (different weights per time
    # step). Select the checkpoint on tune, not on the held-out evaluation.
    network = MLPClassifier(
        hidden_layer_sizes=(recipe.hidden_units,),
        random_state=recipe.seed,
        batch_size=min(128, len(train_y)),
    )
    balanced = compute_sample_weight("balanced", train_y).astype(np.float32)
    tune_weights = compute_sample_weight("balanced", tune_y)
    best_loss = float("inf")
    best = None
    for epoch in range(1, recipe.epochs + 1):
        network.partial_fit(train_x, train_y, classes=[0, 1], sample_weight=balanced)
        scores = network.predict_proba(tune_x)[:, 1].astype(np.float64)
        correct = np.where(tune_y == 1, scores, 1 - scores)
        loss = np.average(-np.log(np.clip(correct, 1e-12, 1)), weights=tune_weights)
        if loss < best_loss:
            best_loss = loss
            best = (
                tuple(
                    v.astype(np.float32, copy=True)
                    for pair in zip(network.coefs_, network.intercepts_, strict=True)
                    for v in pair
                ),
                scores,
                epoch,
            )
    if best is None:
        raise ValueError("Training produced no finite checkpoint")
    return best


def _threshold(scores: np.ndarray, truth: np.ndarray) -> float:
    """Choose a class threshold by tune-window F1, breaking ties conservatively."""

    def rank(t: float) -> tuple[float, float]:
        selected = scores >= t
        tp = np.count_nonzero(selected & truth)
        return 2 * tp / (np.count_nonzero(selected) + np.count_nonzero(truth)), t

    return float(max(np.linspace(0.51, 0.99, 49), key=rank))


def _export(path: Path, frames: int, weights: tuple[np.ndarray, ...]) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [
            helper.make_node("Flatten", ["pose"], ["flat"], axis=1),
            helper.make_node("Gemm", ["flat", "w0", "b0"], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["relu"]),
            helper.make_node("Gemm", ["relu", "w1", "b1"], ["logit"]),
            helper.make_node("Sigmoid", ["logit"], ["score"]),
        ],
        "frigate-slip-coco17-v1",
        [helper.make_tensor_value_info("pose", TensorProto.FLOAT, [1, frames, 17, 4])],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, 1])],
        [
            numpy_helper.from_array(w, name)
            for name, w in zip(("w0", "b0", "w1", "b1"), weights, strict=True)
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


class _ParityRunner:
    """Single-threaded CPU export check, independent of Frigate GPU startup."""

    device_name = "CPU"

    def __init__(self, path: str, _device: str, _model_type: str) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            path, options, providers=["CPUExecutionProvider"]
        )

    def get_input_names(self) -> list[str]:
        """Return the actual graph inputs for the candidate loader."""
        return [i.name for i in self.session.get_inputs()]

    def run(self, inputs: dict) -> list:
        """Execute the exported graph, not the checkpoint implementation."""
        return list(self.session.run(None, inputs))


def train(
    split_file: Path, recipe_file: Path, output: Path, *, smoke_test: bool = False
) -> None:
    """Fit on train, select on tune, and publish an unapproved candidate to a new directory."""
    raw = split_file.read_bytes()
    split = SplitManifest.model_validate_json(raw)
    recipe_bytes = recipe_file.read_bytes()
    recipe = TrainingRecipe.model_validate_json(recipe_bytes)
    if smoke_test != (split.data_kind == "synthetic"):
        raise ValueError(
            "Synthetic fixtures require smoke-test mode; real candidate training requires licensed real traces"
        )
    if hashlib.sha256(raw).hexdigest() != recipe.split_sha256:
        raise ValueError("Split checksum differs from frozen recipe")
    sources = Counter(key for source in recipe.sources for key in source.clip_ids)
    if sources != Counter(c.id for c in split.clips):
        raise ValueError("Each clip must have exactly one attributable data source")
    spec = SlipWindowSpec(
        frames=recipe.frames,
        sample_hz=5,
        jitter_fraction=0.24,
        min_joint_confidence=0.3,
        min_valid_joints=8,
        min_torso_px=4,
    )
    if spec.history_s > split.history_s or spec.frames > split.max_history_samples:
        raise ValueError("The model window does not fit in the configured history")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace {output}")
    train_x, train_y, train_counts = _examples(split_file.parent, split, "train", spec)
    tune_x, tune_y, tune_counts = _examples(split_file.parent, split, "tune", spec)
    weights, scores, epoch = _fit(train_x, train_y, tune_x, tune_y, recipe)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        name = "fixture-slip-smoke" if smoke_test else "slip-coco17-v1"
        artifact = folder / f"{name}.onnx"
        w0, b0, w1, b1 = weights
        np.savez(folder / "checkpoint.npz", w0=w0, b0=b0, w1=w1, b1=b1)
        _export(artifact, spec.frames, weights)
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        manifest = SlipModelSpec(
            **spec.model_dump(),
            format="frigate-slip-coco17-xycm-v1",
            model_version=f"{name}:{digest[:12]}",
            source="recipe.json",
            license=recipe.weights_license,
            artifact_filename=artifact.name,
            artifact_sha256=digest,
            split_manifest_sha256=recipe.split_sha256,
            negative_max=1 - _threshold(1 - scores, tune_y == 0),
            positive_min=_threshold(scores, tune_y == 1),
        )
        manifest_path = folder / "model.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n")
        candidate = CandidateSlipModel.load(
            manifest_path, device="CPU", runner_factory=_ParityRunner
        )
        # The saved checkpoint is exactly the network that produced `scores`.
        for row, expected in zip(tune_x, scores, strict=True):
            actual, _ = candidate.score_tensor(row.reshape(1, spec.frames, 17, 4))
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        (folder / "recipe.json").write_bytes(recipe_bytes)
        # CPU and GPU installations expose the same module under different
        # distribution names. Record the version that actually ran parity.
        import onnxruntime as ort

        report = {
            "status": "synthetic_functional_check_only"
            if smoke_test
            else "unvalidated",
            "data_kind": split.data_kind,
            "selected_epoch": epoch,
            "window_counts": {"train": train_counts, "tune": tune_counts},
            "parity_windows": len(tune_x),
            "pipeline_version": split.pipeline_version,
            "python": platform.python_version(),
            "packages": {
                **{
                    n: version(n)
                    for n in ("numpy", "scipy", "scikit-learn", "onnx", "pydantic")
                },
                "onnxruntime": ort.__version__,
            },
            "source_sha256": {
                n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                for n in ("slip_training.py", "slip_evaluation.py", "slip.py")
            },
        }
        (folder / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        shutil.copytree(folder, output)


def main(argv: Sequence[str] | None = None) -> int:
    """Train a candidate in a new directory or print the offline recipe schema."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Only for a synthetic functional test, never for a release candidate.",
    )
    parser.add_argument("--split", type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.schema:
        print(json.dumps(TrainingRecipe.model_json_schema(), indent=2))
        return 0
    if not (args.split and args.recipe and args.output):
        parser.error("--split, --recipe and --output are required")
    try:
        train(args.split, args.recipe, args.output, smoke_test=args.smoke_test)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
