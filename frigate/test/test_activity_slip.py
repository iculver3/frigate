"""Slip adapter and evaluation interface checks. No fixture estimates accuracy."""

import base64
import hashlib
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError

from frigate.data_processing.common.fall_detection import slip
from frigate.data_processing.common.fall_detection import slip_evaluation as ev
from frigate.data_processing.common.fall_detection.contracts import PoseSample

FIXTURE = Path(__file__).parent / "fixtures" / "activity_analysis" / "v1.json"
# Opset 13 test graph: pose[1,3,17,4] -> ReduceMean -> Flatten -> Sigmoid.
# No learned weights. Kept here, not in the model registry or runtime.
TEST_GRAPH = base64.b64decode(
    "CAg6lQEKGAoEcG9zZRIEbWVhbiIKUmVkdWNlTWVhbgoVCgRtZWFuEgRmbGF0IgdGbGF0dGVu"
    "ChYKBGZsYXQSBXNjb3JlIgdTaWdtb2lkEhFzeW50aGV0aWMtc2xpcC1pb1oeCgRwb3NlEhYK"
    "FAgBEhAKAggBCgIIAwoCCBEKAggEYhcKBXNjb3JlEg4KDAgBEggKAggBCgIIAUICEA0="
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestSlip(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = self.root / "model.json"
        (self.root / "fixture.onnx").write_bytes(TEST_GRAPH)
        self.spec = {
            "format": "frigate-slip-coco17-xycm-v1",
            "model_version": "synthetic-only",
            "source": "test fixture",
            "license": "fixture",
            "artifact_filename": "fixture.onnx",
            "artifact_sha256": _sha(TEST_GRAPH),
            "split_manifest_sha256": "0" * 64,
            "frames": 3,
            "sample_hz": 10,
            "jitter_fraction": 0.2,
            "min_joint_confidence": 0.5,
            "min_valid_joints": 10,
            "min_torso_px": 0.5,
            "negative_max": 0.3,
            "positive_min": 0.75,
        }
        self.manifest.write_text(json.dumps(self.spec))
        joints = json.loads(FIXTURE.read_text())["pose_window"][0]
        self.pose = PoseSample(
            source_kind="upload",
            source_id="clip",
            track_id="1",
            source_time_s=0,
            joints_xy_px=tuple((x, y) for x, y in joints["joints_xy_px"]),
            confidences=tuple(joints["confidences"]),
            valid_mask=tuple(joints["valid_mask"]),
        )
        self.window = [replace(self.pose, source_time_s=t) for t in (0, 0.1, 0.2)]
        self.runner = Mock(device_name="test-device")
        self.runner.get_input_names.return_value = ["pose"]
        self.runner.run.return_value = [np.array([[0.9]], dtype=np.float32)]
        self.factory = Mock(return_value=self.runner)

    def candidate(self) -> slip.CandidateSlipModel:
        self.manifest.write_text(json.dumps(self.spec))
        return slip.CandidateSlipModel.load(self.manifest, runner_factory=self.factory)

    def test_release_gate_and_checksum_fail_closed(self) -> None:
        self.assertEqual(
            slip.SlipClassifier().score(self.window).verdict, "unavailable"
        )
        unapproved = slip.SlipClassifier.load(
            self.manifest, runner_factory=self.factory
        )
        assessment = unapproved.score(self.window)
        self.assertEqual(
            (assessment.verdict, assessment.model_version, assessment.evidence_score),
            ("unvalidated", "synthetic-only", None),
        )
        self.factory.assert_not_called()
        (self.root / "fixture.onnx").write_bytes(b"corrupt")
        with self.assertLogs(slip.logger, "ERROR"):
            failed = slip.SlipClassifier.load(
                self.manifest, runner_factory=self.factory
            )
        self.assertEqual(failed.score(self.window).verdict, "unavailable")
        self.factory.assert_not_called()

    def test_native_cpu_onnx_candidate_only(self) -> None:
        model = slip.CandidateSlipModel.load(self.manifest, device="CPU")
        self.assertIn("CPU", model.runner.device_name)
        score = model.evaluate_window(self.window).evidence_score
        self.assertIsNotNone(score)
        self.assertTrue(0 < score < 1)
        self.assertEqual(
            slip.SlipClassifier.load(self.manifest).score(self.window).verdict,
            "unvalidated",
        )

    def test_scores_and_only_explicit_recovery(self) -> None:
        model = self.candidate()
        for v, verdict in (
            (0.9, "positive"),
            (0.5, "insufficient_evidence"),
            (0.1, "negative"),
        ):
            self.runner.run.return_value = [np.array([[v]], dtype=np.float32)]
            result = model.evaluate_window(self.window)
            self.assertEqual(
                (result.action, result.verdict), ("possible_slip", verdict)
            )
            self.assertEqual(
                result.onset_s,
                self.window[-1].source_time_s if verdict == "positive" else None,
            )
            self.assertIsNone(result.recovery_s)
        self.spec["recovery_min"] = 0.8
        self.runner.run.return_value = [np.array([[0.1, 0.95]], dtype=np.float32)]
        self.assertEqual(self.candidate().evaluate_window(self.window).recovery_s, 0.2)

    def test_observed_grid_mask_and_global_motion(self) -> None:
        model = self.candidate()
        xy = tuple(
            (x + 2 if i != 0 else float("nan"), y)
            for i, (x, y) in enumerate(self.pose.joints_xy_px)
        )
        moved = replace(
            self.pose,
            source_time_s=0.208,
            joints_xy_px=xy,
            valid_mask=(False, *self.pose.valid_mask[1:]),
        )
        # The earlier surplus pose cannot displace the actual 0.1 s sample.
        window = [
            self.pose,
            replace(self.pose, source_time_s=0.05),
            self.window[1],
            moved,
        ]
        self.assertEqual(model.evaluate_window(window).verdict, "positive")
        tensor = self.runner.run.call_args.args[0]["pose"]
        self.assertEqual(
            (tensor.shape, tensor.dtype), ((1, 3, 17, 4), np.dtype("float32"))
        )
        np.testing.assert_array_equal(tensor[0, -1, 0], [0, 0, 0, 0])
        self.assertAlmostEqual(tensor[0, -1, 11, 0] - tensor[0, 0, 11, 0], 2)
        self.assertEqual(tensor[0, 1, 11, 0], tensor[0, 0, 11, 0])

    def test_abstains_without_scoring_bad_windows(self) -> None:
        model = self.candidate()
        hidden = (*self.pose.valid_mask[:15], False, False)
        for window in (
            [],
            self.window[:2],
            self.window[::-1],
            [self.pose, self.pose, self.window[2]],
            [replace(self.pose, source_time_s=t) for t in (0, 0.2, 0.4)],
            [*self.window[:-1], replace(self.window[-1], track_id="new-person")],
            [*self.window[:-1], replace(self.window[-1], source_id="new-source")],
            [*self.window[:-1], replace(self.window[-1], source_time_s=float("nan"))],
            [replace(s, valid_mask=hidden) for s in self.window],
            [replace(s, confidences=(0.4,) * 17) for s in self.window],
            [replace(s, joints_xy_px=((2, 2),) * 17) for s in self.window],
        ):
            with self.subTest(window_length=len(window)):
                result = model.evaluate_window(window)
                self.assertEqual(result.verdict, "insufficient_evidence")
                self.assertIsNone(result.evidence_score)
        self.assertEqual(self.runner.run.call_count, 1)  # Load-time I/O check.

    def test_bad_metadata_or_outputs_never_emit_alerts(self) -> None:
        for spec in (
            {**self.spec, "validated": True},
            {**self.spec, "artifact_filename": "../fixture.onnx"},
            {**self.spec, "sample_hz": 0},
            {**self.spec, "positive_min": 0.1},
        ):
            with self.assertRaises(ValidationError):
                slip.SlipModelSpec.model_validate(spec)
        self.runner.get_input_names.return_value = ["not-pose"]
        with self.assertRaises(ValueError):
            self.candidate()
        self.runner.get_input_names.return_value = ["pose"]
        for bad in (
            [],
            [np.float32(0.5)],
            [np.array([[1.1]], dtype=np.float32)],
            [np.array([[0.5]], dtype=np.float64)],
            [np.array([[np.nan]], dtype=np.float32)],
        ):
            self.runner.run.return_value = bad
            with self.assertRaises(ValueError):
                self.candidate()

    def test_runtime_backend_failure_disables_only_this_classifier(self) -> None:
        with patch.object(
            slip, "APPROVED_MANIFESTS", {_sha(self.manifest.read_bytes())}
        ):
            classifier = slip.SlipClassifier.load(
                self.manifest, runner_factory=self.factory
            )
        self.assertEqual(classifier.score(self.window).verdict, "positive")
        self.runner.run.side_effect = RuntimeError("test backend failure")
        with self.assertLogs(slip.logger, "ERROR"):
            self.assertEqual(classifier.score(self.window).verdict, "unavailable")
        self.assertEqual(classifier.score(self.window).verdict, "unavailable")
        self.assertEqual(self.runner.run.call_count, 3)

    def split(self) -> dict:
        events = [
            {
                "person_id": "heldout",
                "label": label,
                "onset_s": start,
                "end_s": start + 0.5,
                "person_detected_during_event": start != 5,
            }
            for start, label in enumerate(
                (
                    "slip_recovery",
                    "trip",
                    "fall_without_slip",
                    "hard_negative",
                    "ambiguous",
                    "slip_other",
                )
            )
        ]
        clips = []
        for name in ("train", "tune", "heldout"):
            clip_hash = _sha(name.encode())
            frames = [
                {
                    "time_s": p.source_time_s,
                    "pose": {
                        "joints_xy_px": p.joints_xy_px,
                        "confidences": p.confidences,
                        "valid_mask": p.valid_mask,
                    },
                }
                for p in self.window
            ]
            trace = json.dumps(
                {
                    "format": "frigate-slip-trace-v1",
                    "clip_sha256": clip_hash,
                    "tracks": [{"id": "track1", "person_id": name, "frames": frames}],
                }
            )
            if name == "heldout":
                (self.root / "heldout.json").write_text(trace)
            clips.append(
                {
                    "id": name,
                    "split": name,
                    "camera": name,
                    "people": [name],
                    "session": name,
                    "camera_start_s": 0,
                    "duration_s": 10,
                    "lighting": "night",
                    "viewpoint": "side",
                    "occlusion": "partial",
                    "clip_sha256": clip_hash,
                    "trace_file": name + ".json",
                    "trace_sha256": _sha(trace.encode()),
                    "events": events if name == "heldout" else [],
                }
            )
        return {
            "format": "frigate-slip-split-v1",
            "data_kind": "synthetic",
            "pipeline_version": "fixture",
            "decision_grace_s": 1,
            "cooldown_s": 1,
            "max_gap_s": 0.75,
            "max_history_samples": 128,
            "history_s": 4,
            "targets": {
                "min_slips": 10,
                "min_precision": 0.9,
                "min_recall": 0.9,
                "max_false_alerts_per_camera_hour": 1,
                "max_p95_delay_s": 1,
            },
            "clips": clips,
        }

    def test_event_matching_and_denominators(self) -> None:
        manifest = ev.SplitManifest.model_validate(self.split())
        clip = manifest.clips[-1]
        counts = ev._Counts()
        counts.add(
            clip,
            [ev._Alert("heldout", t) for t in (0.2, 0.3, 1.2, 2.2, 3.2, 4.2)]
            + [ev._Alert(None, 5.1)],
            Counter(),
            manifest.decision_grace_s,
        )
        result = counts.report()
        self.assertEqual(result["matched_events"], {"slip_recovery": 1})
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["slips_without_primary_person_detection"], 1)
        self.assertEqual(result["missed_slips_without_primary_person_detection"], 1)
        self.assertEqual(
            result["false_alerts"],
            {
                "slip_recovery": 1,
                "trip": 1,
                "fall_without_slip": 1,
                "hard_negative": 1,
                "background": 1,
            },
        )
        self.assertEqual(result["ignored_ambiguous_alerts"], 1)
        self.assertEqual(result["precision"]["total"], 6)
        self.assertEqual(result["recall"]["total"], 2)
        self.assertEqual(result["camera_hours"], 10 / 3600)
        self.assertEqual(result["decision_delay_s"]["p95"], 0.2)

    def test_split_isolation_and_overlapping_exposure(self) -> None:
        split = self.split()
        for field in ("people", "camera", "session", "clip_sha256", "id"):
            invalid = deepcopy(split)
            invalid["clips"][0][field] = invalid["clips"][-1][field]
            with self.assertRaises(ValidationError):
                ev.SplitManifest.model_validate(invalid)
        duplicate = {**split["clips"][-1], "id": "other", "clip_sha256": "f" * 64}
        split["clips"].append(duplicate)
        with self.assertRaisesRegex(ValidationError, "Overlapping camera exposure"):
            ev.SplitManifest.model_validate(split)

    def test_replay_keeps_one_alert_until_observed_recovery(self) -> None:
        manifest = ev.SplitManifest.model_validate(self.split())
        trace = ev.PoseTrace.model_validate_json(
            (self.root / "heldout.json").read_bytes()
        )
        track = trace.tracks[0]
        track.frames.extend(
            ev.Frame(time_s=t, pose=track.frames[0].pose) for t in (0.3, 0.4, 0.5, 0.6)
        )
        self.spec["recovery_min"] = 0.8
        self.runner.run.return_value = [np.array([[0, 0]], dtype=np.float32)]
        model = self.candidate()
        # Window decisions: start, repeated positive, negative without recovery,
        # explicitly observed recovery, repeated positive within cooldown.
        self.runner.run.side_effect = [
            [np.array([scores], dtype=np.float32)]
            for scores in ((0.9, 0), (0.9, 0), (0.1, 0), (0.1, 0.9), (0.9, 0))
        ]
        alerts, counts = ev._replay(model, manifest, manifest.clips[-1], trace)
        self.assertEqual(alerts, [ev._Alert("heldout", 0.2)])
        self.assertEqual(
            counts, {"insufficient_evidence": 2, "positive": 3, "negative": 2}
        )

    def test_missing_pose_and_track_fragments_do_not_complete_window(self) -> None:
        manifest = ev.SplitManifest.model_validate(self.split())
        trace = ev.PoseTrace.model_validate_json(
            (self.root / "heldout.json").read_bytes()
        )
        track = trace.tracks[0]
        track.frames[1] = ev.Frame(time_s=0.1, pose=None)
        trace.tracks.append(
            ev.Track(id="fragment", person_id=track.person_id, frames=track.frames[-1:])
        )
        alerts, counts = ev._replay(
            self.candidate(), manifest, manifest.clips[-1], trace
        )
        self.assertFalse(alerts)
        self.assertEqual(counts, {"insufficient_evidence": 3, "missing_pose": 1})
        self.assertEqual(self.runner.run.call_count, 1)  # Shape check only.

    def test_reproducible_heldout_only_and_hash_checks(self) -> None:
        split_file = self.root / "split.json"
        split_file.write_text(json.dumps(self.split()))
        self.spec["split_manifest_sha256"] = _sha(split_file.read_bytes())
        model = self.candidate()
        report = ev.evaluate(split_file, model)
        self.assertEqual(report, ev.evaluate(split_file, model))
        self.assertEqual(
            report["coverage_windows"], {"insufficient_evidence": 2, "positive": 1}
        )
        self.assertEqual(report["status"], "unvalidated")
        self.assertNotIn("overall", report)  # Never claim synthetic accuracy.
        self.assertNotIn("meets_locked_targets", report)
        split_file.write_text(split_file.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "exact split"):
            ev.evaluate(split_file, model)
        self.spec["split_manifest_sha256"] = _sha(split_file.read_bytes())
        (self.root / "heldout.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Trace checksum"):
            ev.evaluate(split_file, self.candidate())

    def test_cli_schemas_missing_inputs_and_cpu_replay(self) -> None:
        for schema in ("split", "trace", "model"):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(ev.main(["--schema", schema]), 0)
            self.assertIn("properties", json.loads(output.getvalue()))
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertNotEqual(ev.main([]), 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "unavailable")
        split_file = self.root / "split.json"
        split_file.write_text(json.dumps(self.split()))
        self.spec["split_manifest_sha256"] = _sha(split_file.read_bytes())
        self.manifest.write_text(json.dumps(self.spec))
        output = io.StringIO()
        with redirect_stdout(output):
            code = ev.main(["--model", str(self.manifest), "--split", str(split_file)])
        report = json.loads(output.getvalue())
        self.assertEqual(code, 0, report)
        self.assertEqual(report["reason"], "synthetic_functional_check_only")
        self.assertEqual(report["heldout_clips"], 1)
