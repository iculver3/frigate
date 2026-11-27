"""Offline development-only slip training with weak labels on entire clips."""

import argparse
import hashlib
import json
import platform
import shutil
from collections import Counter
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .slip import (
    CandidateSlipModel,
    Digest,
    Identifier,
    SlipModelSpec,
    SlipWindowSpec,
    pose_tensor,
)
from .slip_evaluation import PoseTrace, observed_windows
from .slip_training import _ParityRunner

POSITIVE = {"slip_with_fall", "slip_perturbation", "slip_recovery"}
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


class _Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class Source(_Schema):
    """Rights and attribution for camera clips or supplemental motion."""

    citation: Identifier
    attribution: str = Field(min_length=1)
    license: Identifier
    modifications: str = Field(min_length=1)


class ClipBag(_Schema):
    """A weak label is about a recording, not a track, window, or timestamp."""

    id: Identifier
    source: Identifier
    kind: Literal["camera", "projected", "simulated"]
    label: Literal[
        "slip_with_fall",
        "slip_perturbation",
        "slip_recovery",
        "trip",
        "fall_without_slip",
        "ordinary_activity",
    ]
    partition: Literal["dev-fit", "dev-check"]
    subject: Identifier | None
    duration_s: float = Field(gt=0)
    stimulus_interval_s: tuple[float, float] | None = None
    clip_sha256: Digest
    trace_file: Identifier
    trace_sha256: Digest


class DevelopmentInventory(_Schema):
    """Frozen development partitions. There is no final-test partition here."""

    format: Literal["frigate-slip-development-bags-v1"]
    group: Literal["DEVELOPMENT"]
    pipeline: Identifier
    weights_license: Identifier
    sources: dict[Identifier, Source]
    clips: list[ClipBag] = Field(min_length=1)

    @model_validator(mode="after")
    def check_partition(self) -> Self:
        """Keep known subjects together and all non-camera examples in fitting."""
        if set(self.sources) != {c.source for c in self.clips}:
            raise ValueError("Every recording must have an attributable source")
        for key in ("id", "clip_sha256", "trace_file", "trace_sha256"):
            if len({getattr(c, key) for c in self.clips}) != len(self.clips):
                raise ValueError(f"Duplicate recording {key}")
        groups: dict[tuple[str, str], str] = {}
        for c in self.clips:
            if c.kind != "camera" and c.partition != "dev-fit":
                raise ValueError("Supplemental motion is training only")
            if c.stimulus_interval_s is not None:
                start, end = c.stimulus_interval_s
                if c.kind != "projected" or not 0 <= start < end <= c.duration_s:
                    raise ValueError("Invalid projected stimulus interval")
            if (
                c.subject is not None
                and groups.setdefault((c.source, c.subject), c.partition) != c.partition
            ):
                raise ValueError("Subject crosses development partitions")
        return self


def tensors(root: Path, bag: ClipBag, spec: SlipWindowSpec) -> np.ndarray:
    """Return all and only quality-eligible windows of the registered recording."""
    path = (root / bag.trace_file).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Trace outside development directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != bag.trace_sha256:
        raise ValueError("Trace checksum mismatch")
    trace = PoseTrace.model_validate_json(raw)
    if trace.clip_sha256 != bag.clip_sha256 or len({t.id for t in trace.tracks}) != len(
        trace.tracks
    ):
        raise ValueError("Mismatched clip or duplicate track")
    windows = []
    for track in trace.tracks:
        previous_bucket = -1
        for t, window in observed_windows(
            track, bag.id, bag.duration_s, 0.75, 4.0, 128
        ):
            bucket = int((t + 1e-8) * 5)
            if bucket <= previous_bucket:
                raise ValueError("Expected one sample per 5 Hz bucket")
            previous_bucket = bucket
            # Belt timing identifies the stimulus, not a human event or
            # recovery. Only pool responses near it in these projected bags.
            if bag.stimulus_interval_s is not None:
                start, end = bag.stimulus_interval_s
                if not start <= t <= end + 1:
                    continue
            tensor = pose_tensor(window, spec)
            if tensor is not None:
                windows.append(tensor[0])
    return np.asarray(windows, np.float32).reshape(-1, spec.frames, 17, 4)


def _features(pose: np.ndarray) -> np.ndarray:
    # Only observed motion contributes. A joint disappearing between two
    # samples is not evidence of a sudden displacement towards the origin.
    xy, valid = pose[:, :, 5:, :2], pose[:, :, 5:, 3:4]
    hips = xy[:, -1:, 6:8].mean(axis=2, keepdims=True)
    posture = ((xy[:, -1:] - hips) * valid[:, -1:]).reshape(len(xy), -1)
    motion = (xy[:, 1:] - xy[:, :-1]) * valid[:, 1:] * valid[:, :-1]
    features = np.concatenate((posture, (4 * motion).reshape(len(xy), -1)), axis=1)
    return np.asarray(np.clip(features, -5, 5), dtype=np.float32)


def _export(path: Path, frames: int, weights: tuple[np.ndarray, ...]) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    initial = [
        numpy_helper.from_array(w, name)
        for name, w in zip(("w", "b", "v", "c"), weights, strict=True)
    ]
    nodes = []

    def constant(name: str, value: np.ndarray) -> str:
        initial.append(numpy_helper.from_array(value, name))
        return name

    def op(kind: str, inputs: list[str], output: str, **attrs: int | list[int]) -> str:
        nodes.append(helper.make_node(kind, inputs, [output], **attrs))
        return output

    def cut(
        x: str, name: str, starts: list[int], ends: list[int], axes: list[int]
    ) -> str:
        args = [
            constant(name + str(i), np.asarray(v, np.int64))
            for i, v in enumerate((starts, ends, axes))
        ]
        return op("Slice", [x, *args], name)

    xy = cut("pose", "xy", [5, 0], [17, 2], [2, 3])
    valid = cut("pose", "valid", [5, 3], [17, 4], [2, 3])
    last = cut(xy, "last", [frames - 1], [frames], [1])
    last_valid = cut(valid, "last_valid", [frames - 1], [frames], [1])
    hips = op(
        "ReduceMean", [cut(last, "pelvis", [6], [8], [2])], "hips", axes=[2], keepdims=1
    )
    relative = op("Sub", [last, hips], "relative")
    posture = op(
        "Flatten",
        [op("Mul", [relative, last_valid], "masked_posture")],
        "posture",
        axis=1,
    )
    diff = op(
        "Sub",
        [cut(xy, "next", [1], [frames], [1]), cut(xy, "prev", [0], [frames - 1], [1])],
        "diff",
    )
    for name, start, end in (("m1", 1, frames), ("m0", 0, frames - 1)):
        diff = op("Mul", [diff, cut(valid, name, [start], [end], [1])], name + "_diff")
    scaled = op("Mul", [diff, constant("scale", np.array(4, np.float32))], "scaled")
    flat = op(
        "Concat",
        [posture, op("Flatten", [scaled], "motion", axis=1)],
        "features",
        axis=1,
    )
    x = op(
        "Clip",
        [
            flat,
            constant("lo", np.array(-5, np.float32)),
            constant("hi", np.array(5, np.float32)),
        ],
        "bounded",
    )
    hidden = op("Tanh", [op("Gemm", [x, "w", "b"], "pre")], "hidden")
    op("Sigmoid", [op("Gemm", [hidden, "v", "c"], "logit")], "score")
    graph = helper.make_graph(
        nodes,
        "slip-motion-bag-v1",
        [helper.make_tensor_value_info("pose", TensorProto.FLOAT, [1, frames, 17, 4])],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, 1])],
        initial,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def _fit(
    bags: list[tuple[ClipBag, np.ndarray]], seed: int
) -> tuple[tuple[np.ndarray, ...], dict]:
    from scipy.optimize import minimize
    from scipy.special import expit

    xs, ys, kinds = [], [], []
    for bag, raw in bags:
        if bag.partition != "dev-fit" or not len(raw):
            continue
        mirror = raw[:, :, MIRROR, :].copy()
        mirror[..., 0] *= -1
        for view in (raw, mirror):
            xs.append(_features(view))
            ys.append(int(bag.label in POSITIVE))
            kinds.append(bag.kind)
    y, kind = np.array(ys), np.array(kinds)
    if set(y[kind == "camera"]) != {0, 1}:
        raise ValueError("Fit needs usable real camera bags of both classes")
    # Each clip is weighted once irrespective of its duration or track count.
    # Supplemental data contributes at most 20% of the loss for either class.
    balance = np.zeros(len(y))
    for label in (0, 1):
        real, extra = (
            (y == label) & (kind == "camera"),
            (y == label) & (kind != "camera"),
        )
        extra_weight = 0.1 if extra.any() else 0.0
        balance[real] = (0.5 - extra_weight) / real.sum()
        if extra.any():
            balance[extra] = extra_weight / extra.sum()
    lengths = np.array([len(a) for a in xs])
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    index = np.repeat(np.arange(len(y)), lengths)
    x = np.concatenate(xs).astype(np.float64)
    hidden, dims = 16, x.shape[1]
    shapes = [(dims, hidden), (hidden,), (hidden, 1), (1,)]
    offsets = np.cumsum([0, *(int(np.prod(s)) for s in shapes)])

    def split(theta: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(
            theta[a:b].reshape(s)
            for a, b, s in zip(offsets[:-1], offsets[1:], shapes, strict=True)
        )

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b, v, c = split(theta)
        h = np.tanh(x @ w + b)
        logit = (h @ v + c).ravel()
        # Smooth maximum over windows, never a frame-level target. Subtract
        # log(length) so longer clips are not automatically more positive.
        maxima = np.maximum.reduceat(logit, starts)
        ex = np.exp((logit - maxima[index]) / 0.35)
        sums = np.add.reduceat(ex, starts)
        pooled = maxima + 0.35 * np.log(sums / lengths)
        loss = np.dot(balance, np.logaddexp(0, pooled) - y * pooled)
        dz = (balance * (expit(pooled) - y))[index] * ex / sums[index]
        dh = dz[:, None] * v.T * (1 - h * h)
        reg = 0.001
        grad = [
            x.T @ dh + reg * w,
            dh.sum(0),
            h.T @ dz[:, None] + reg * v,
            dz.sum(keepdims=True),
        ]
        return float(
            loss + 0.5 * reg * (np.sum(w * w) + np.sum(v * v))
        ), np.concatenate([g.ravel() for g in grad])

    rng = np.random.default_rng(seed)
    initial = np.concatenate(
        [rng.normal(0, 0.12, s).ravel() if len(s) == 2 else np.zeros(s) for s in shapes]
    )
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 180, "ftol": 1e-9},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Nonfinite weak training result")
    return tuple(w.astype(np.float32) for w in split(result.x)), {
        "iterations": int(result.nit),
        "loss": float(result.fun),
        "stop": str(result.message),
    }


def train(
    inventory: Path, digest: str, output: Path, frames: int = 4, seed: int = 17
) -> None:
    """Fit on development bags, select a development threshold, and verify ONNX."""
    import onnxruntime as ort
    from scipy.special import expit

    raw = inventory.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Development inventory checksum mismatch")
    data = DevelopmentInventory.model_validate_json(raw)
    spec = SlipWindowSpec(
        frames=frames,
        sample_hz=5,
        jitter_fraction=0.24,
        min_joint_confidence=0.3,
        min_valid_joints=8,
        min_torso_px=4,
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    bags = [(c, tensors(inventory.parent, c, spec)) for c in data.clips]
    weights, fit = _fit(bags, seed)
    w, b, v, c = weights
    predictions = []
    for clip, batch in bags:
        scores = (
            expit(np.tanh(_features(batch) @ w + b) @ v + c).ravel()
            if len(batch)
            else None
        )
        predictions.append((clip, scores))
    check = [
        (clip.label in POSITIVE, float(scores.max()) if scores is not None else None)
        for clip, scores in predictions
        if clip.partition == "dev-check"
    ]
    if {y for y, score in check if score is not None} != {False, True}:
        raise ValueError("Dev-check needs usable real camera bags of both classes")

    def rank(t: float) -> tuple[float, float]:
        selected = [y for y, score in check if score is not None and score >= t]
        return 2 * sum(selected) / (len(selected) + sum(y for y, _ in check)), t

    threshold = float(max(np.linspace(0.05, 0.95, 91), key=rank))
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        model_path = folder / "slip-motion-bag-v1.onnx"
        _export(model_path, frames, weights)
        model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        manifest = SlipModelSpec(
            **spec.model_dump(),
            format="frigate-slip-coco17-xycm-v1",
            model_version=f"slip-motion-bag-v1:{model_hash[:12]}",
            source="development.json",
            license=data.weights_license,
            artifact_filename=model_path.name,
            artifact_sha256=model_hash,
            split_manifest_sha256=digest,
            negative_max=min(0.2, threshold / 2),
            positive_min=threshold,
        )
        spec_path = folder / "model.json"
        spec_path.write_text(manifest.model_dump_json(indent=2) + "\n")
        np.savez(folder / "checkpoint.npz", w=w, b=b, v=v, c=c)
        model = CandidateSlipModel.load(spec_path, runner_factory=_ParityRunner)
        report_rows = []
        for (clip, batch), (_, scores) in zip(bags, predictions, strict=True):
            if scores is not None:
                actual = [model.score_tensor(t[None])[0] for t in batch]
                np.testing.assert_allclose(actual, scores, atol=2e-6, rtol=1e-5)
            report_rows.append(
                {
                    "id": clip.id,
                    "partition": clip.partition,
                    "kind": clip.kind,
                    "label": clip.label,
                    "windows": len(batch),
                    "max_score": float(scores.max()) if scores is not None else None,
                }
            )
        (folder / "development.json").write_bytes(raw)
        (folder / "training.json").write_text(
            json.dumps(
                {
                    "status": "unvalidated_development_only",
                    "supervision": "whole_clip",
                    "frames": frames,
                    "seed": seed,
                    "fit": fit,
                    "augmentation": "one horizontal reflection per nonempty fitting bag only",
                    "selection": "maximum per-clip dev-check F1 including no-window positives as misses; not event metrics",
                    "positive_min": threshold,
                    "source_counts": Counter(clip.source for clip, _ in bags),
                    "python": platform.python_version(),
                    "packages": {
                        **{
                            p: version(p)
                            for p in ("numpy", "scipy", "pydantic", "onnx")
                        },
                        "onnxruntime": ort.__version__,
                    },
                    "source_sha256": {
                        n: hashlib.sha256(
                            Path(__file__).with_name(n).read_bytes()
                        ).hexdigest()
                        for n in (
                            "slip_candidate.py",
                            "slip.py",
                            "slip_evaluation.py",
                            "slip_training.py",
                        )
                    },
                    "clips": report_rows,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        shutil.copytree(folder, output)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a licensed weak-label fit; no release or runtime approval is modified."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", action="store_true")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frames", type=int, choices=range(2, 16), default=4)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.schema:
        print(json.dumps(DevelopmentInventory.model_json_schema(), indent=2))
        return 0
    if not (args.inventory and args.sha256 and args.output):
        parser.error("--inventory, --sha256 and --output required")
    train(args.inventory, args.sha256, args.output, args.frames, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
