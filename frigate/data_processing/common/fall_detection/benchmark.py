"""Pose throughput on synthetic pixels; not an accuracy or live workload benchmark."""

import argparse
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .contracts import TrackSample
from .model import MODEL_MANIFEST, _load, load_pose_estimator


def main() -> int:
    """Verify kernel placement in a probe run, then time a non-profiled runner."""
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--device", default="AUTO")
    parser.add_argument("--runs", default=50, type=int)
    parser.add_argument("--warmup", default=5, type=int)
    parser.add_argument(
        "--allow-cpu", action="store_true", help="Functional smoke only"
    )
    args = parser.parse_args()
    if not 1 <= args.runs <= 10000 or not 0 <= args.warmup <= 1000:
        parser.error("Choose 1..10000 runs and 0..1000 warmup iterations")
    sample = TrackSample(
        source_kind="upload",
        source_id="benchmark",
        track_id="synthetic",
        source_time_s=0,
        box_xyxy_px=(0, 0, 144, 256),
        crop_to_frame_transform=(1, 0, 0, 0, 1, 0),
        crop=np.zeros((256, 144, 3), np.uint8),
    )
    with tempfile.TemporaryDirectory(prefix="pose-profile-") as tmp:
        probe, session = _load(
            args.model_path, args.device, 0.3, str(Path(tmp) / "rtmo")
        )
        probe.estimate(sample)
        loaded = probe.runner.device_name
        events = json.loads(Path(session.end_profiling()).read_text())
        del probe, session
    nodes: Counter[str] = Counter()
    gpu_compute_nodes = 0
    for event in events:
        node = event.get("args", {})
        provider = node.get("provider")
        if not provider or event.get("cat") != "Node":
            continue
        nodes[provider] += 1
        # A mixed graph may run shape/NMS on CPU. A registration or memcpy
        # on its own doesn't demonstrate GPU compute.
        op = node.get("op_name", "")
        if provider in (
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
            "ROCMExecutionProvider",
        ) and ("Conv" in op or "MatMul" in op or "TRTEngineOp" in op):
            gpu_compute_nodes += 1
    print(
        json.dumps(
            {
                "probe_device": loaded,
                "profile_nodes_by_provider": nodes,
                "gpu_compute_nodes": gpu_compute_nodes,
            }
        )
    )
    if not args.allow_cpu and not gpu_compute_nodes:
        parser.exit(
            2, "GPU evidence missing: no supported GPU compute kernel in trace\n"
        )

    estimator = load_pose_estimator(args.model_path, args.device)
    if estimator.runner.device_name != loaded:
        parser.exit(
            2, "Timed runner selected a different device than the profile probe\n"
        )
    for _ in range(args.warmup):
        estimator.estimate(sample)
    durations = []
    for _ in range(args.runs):
        before = time.perf_counter()
        estimator.estimate(sample)
        durations.append(time.perf_counter() - before)
    manifest = json.loads(MODEL_MANIFEST.read_text())
    print(
        json.dumps(
            {
                "workload": "synthetic blank person crop; sequential pose estimation only",
                "model_sha256": manifest["sha256"],
                "onnxruntime": ort.__version__,
                "requested_device": args.device,
                "loaded_device": loaded,
                "samples": args.runs,
                "samples_per_second": len(durations) / sum(durations),
                "p50_ms": float(np.percentile(durations, 50)) * 1000,
                "p95_ms": float(np.percentile(durations, 95)) * 1000,
                "fall_accuracy": "unvalidated",
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
