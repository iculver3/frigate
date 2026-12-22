"""Functional tests for development-only clip bags and their portable graph."""

import hashlib
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from frigate.data_processing.common.fall_detection import slip_candidate as candidate


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bag(name, **changes):
    values = dict(
        id=name,
        source="fixture",
        kind="camera",
        label="trip",
        partition="dev-fit",
        subject=None,
        duration_s=3,
        clip_sha256=digest(name.encode()),
        trace_file=f"{name}.json",
        trace_sha256=digest((name + "trace").encode()),
    )
    return candidate.ClipBag(**(values | changes))


def inventory(*clips):
    return candidate.DevelopmentInventory(
        format="frigate-slip-development-bags-v1",
        group="DEVELOPMENT",
        pipeline="test",
        weights_license="fixture only",
        clips=list(clips),
        sources={
            "fixture": candidate.Source(
                citation="unit test",
                license="fixture only",
                attribution="functional fixture",
                modifications="generated",
            )
        },
    )


class TestSlipCandidate(unittest.TestCase):
    def test_no_final_or_supplemental_checks_or_reused_recordings(self):
        with self.assertRaises(ValueError):
            bag("bad", partition="heldout")
        with self.assertRaisesRegex(ValueError, "training only"):
            inventory(bag("p", kind="projected", partition="dev-check"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            inventory(bag("p"), bag("p"))
        with self.assertRaisesRegex(ValueError, "Subject"):
            inventory(
                bag("one", subject="s"), bag("two", subject="s", partition="dev-check")
            )
        with self.assertRaisesRegex(ValueError, "stimulus"):
            inventory(bag("c", stimulus_interval_s=(1.0, 2.0)))

    def test_quality_and_perturbation_timing_do_not_label_missing_windows(self):
        points = [[float(i), 4.0 * i] for i in range(17)]
        pose = {
            "joints_xy_px": points,
            "confidences": [1.0] * 17,
            "valid_mask": [True] * 17,
        }
        clip = bag("p", kind="projected", stimulus_interval_s=(0.6, 1.0))
        frames = [
            {"time_s": i / 5, "pose": None if i == 5 else pose} for i in range(15)
        ]
        trace = dict(
            format="frigate-slip-trace-v1",
            clip_sha256=clip.clip_sha256,
            tracks=[dict(id="1", person_id=None, frames=frames)],
        )
        spec = candidate.SlipWindowSpec(
            frames=3,
            sample_hz=5,
            jitter_fraction=0.24,
            min_joint_confidence=0.3,
            min_valid_joints=8,
            min_torso_px=4,
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / clip.trace_file
            raw = json.dumps(trace).encode()
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "checksum"):
                candidate.tensors(root, clip, spec)
            clip = clip.model_copy(update={"trace_sha256": digest(raw)})
            # Eligible ends: 0.6, 0.8, 1.6, 1.8, 2.0. No filling at 1.0.
            self.assertEqual(candidate.tensors(root, clip, spec).shape, (5, 3, 17, 4))
            frames[1]["time_s"] = 0.03
            raw = json.dumps(trace).encode()
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "5 Hz"):
                candidate.tensors(
                    root, clip.model_copy(update={"trace_sha256": digest(raw)}), spec
                )

    def test_unobserved_displacements_do_not_contribute(self):
        pose = np.zeros((1, 3, 17, 4), np.float32)
        pose[..., 3] = 1
        pose[:, 0, 16, :2] = 4
        pose[:, 0, 16, 3] = 0
        np.testing.assert_array_equal(candidate._features(pose), 0)
        pose[:, 0, 16, 3] = 1
        self.assertGreater(np.abs(candidate._features(pose)).sum(), 0)

    @unittest.skipUnless(find_spec("scipy"), "offline fitting dependency")
    def test_fit_requires_real_camera_classes_even_with_valid_simulations(self):
        raw = np.zeros((1, 3, 17, 4), np.float32)
        with self.assertRaisesRegex(ValueError, "real camera"):
            candidate._fit(
                [
                    (bag("p", kind="simulated", label="slip_recovery"), raw),
                    (bag("n", kind="projected"), raw),
                ],
                17,
            )

    @unittest.skipUnless(
        find_spec("onnx") and find_spec("onnxruntime"), "offline export dependencies"
    )
    def test_graph_matches_masked_kinematics_at_multiple_spans(self):
        rng = np.random.default_rng(11)
        with TemporaryDirectory() as tmp:
            for frames in (3, 6):
                pose = rng.normal(size=(7, frames, 17, 4)).astype(np.float32)
                pose[..., 3] = rng.integers(0, 2, size=pose[..., 3].shape)
                features = candidate._features(pose)
                weights = tuple(
                    rng.normal(0, 0.1, size=s).astype(np.float32)
                    for s in ((features.shape[1], 16), (16,), (16, 1), (1,))
                )
                path = Path(tmp) / f"fixture-{frames}.onnx"
                candidate._export(path, frames, weights)
                runner = candidate._ParityRunner(str(path), "CPU", "slip")
                w, b, v, c = weights
                expected = 1 / (1 + np.exp(-(np.tanh(features @ w + b) @ v + c)))
                actual = np.vstack([runner.run({"pose": x[None]})[0] for x in pose])
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
