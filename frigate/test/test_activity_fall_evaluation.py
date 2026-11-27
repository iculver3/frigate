"""Synthetic upload replay and accounting checks, not an accuracy benchmark."""

import hashlib
import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path

from frigate.data_processing.common.fall_detection import fall_evaluation as ev


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _label(person="subject", label="fall", onset=0.5, end=1.25, **extra):
    return {
        "person_id": person,
        "label": label,
        "onset_s": onset,
        "end_s": end,
        "occluded": False,
        "person_detected_during_event": True,
        **extra,
    }


def _fall_frames():
    anchors = {
        "up": ((50, 30), (50, 60), (50, 85), (50, 110)),
        "moving": ((44, 60), (65, 83), (65, 95), (55, 110)),
        "down": ((40, 103), (70, 105), (95, 107), (120, 106)),
    }
    frames = []
    for i, state in enumerate(["up"] * 3 + ["moving"] + ["down"] * 8):
        t = i / 5
        xy = [(0, 0)] * 17
        for joint, (x, y) in zip((5, 11, 13, 15), anchors[state]):
            xy[joint : joint + 2] = [(x - 2, y), (x + 2, y)]
        frames.append(
            {
                "time_s": t,
                "tracks": {
                    "1": {
                        "person_id": "subject",
                        "dropped": False,
                        "pose": {
                            "joints_xy_px": xy,
                            "confidences": [float(pt != (0, 0)) for pt in xy],
                            "valid_mask": [pt != (0, 0) for pt in xy],
                        },
                    }
                },
            }
        )
    return frames


class TestFallEvaluation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "manifest.json"
        clip_sha = _digest(b"functional-only")
        self.trace = {
            "format": "frigate-upload-fall-trace-v1",
            "clip_sha256": clip_sha,
            "sample_hz": 5,
            "frames": _fall_frames(),
        }
        self.clip = {
            "id": "case",
            "split": "heldout",
            "camera": "fixture-camera",
            "session": "fixture-session",
            "camera_start_s": 0,
            "duration_s": 2.4,
            "people": ["subject"],
            "clip_sha256": clip_sha,
            "trace_file": "pose.json",
            "trace_sha256": "0" * 64,
            "events": [_label()],
        }
        self.manifest = {
            "format": "frigate-upload-fall-split-v1",
            "data_kind": "synthetic",
            "provenance": "unit test only",
            "pipeline_version": "unit-test",
            "detector_sha256": "0" * 64,
            **ev.candidate_info(),
            "sample_hz": 5,
            "max_gap_s": 0.75,
            "history_s": 4,
            "cooldown_s": 3,
            "decision_grace_s": 1,
            "onset_tolerance_s": 0.2,
            "targets": {
                "min_falls": 2,
                "min_camera_hours": 1,
                "min_precision": 0.9,
                "min_recall": 0.8,
                "max_false_alerts_per_camera_hour": 0.1,
                "max_p95_decision_delay_s": 2,
            },
            "clips": [self.clip],
        }

    def write_inputs(self):
        raw = json.dumps(self.trace).encode()
        (self.root / "pose.json").write_bytes(raw)
        self.clip["trace_sha256"] = _digest(raw)
        return self.write_manifest()

    def write_manifest(self):
        raw = json.dumps(self.manifest).encode()
        self.path.write_bytes(raw)
        return _digest(raw)

    def replay(self):
        manifest = ev.FallManifest.model_validate_json(json.dumps(self.manifest))
        trace = ev.FallTrace.model_validate_json(json.dumps(self.trace))
        clip = manifest.clips[0]
        alerts, coverage, observations = ev._replay(manifest, clip, trace)
        decisions, misses = ev._score(manifest, clip, alerts, observations)
        return decisions, misses, coverage

    def test_real_geometry_replays_one_event_and_uses_decision_delay(self):
        decisions, misses, coverage = self.replay()
        self.assertGreater(coverage["positive"], 1)
        self.assertEqual(misses, [])
        (hit,) = decisions
        self.assertEqual(
            (hit["outcome"], hit["person"], hit["track"]), ("matched", "subject", "1")
        )
        self.assertEqual(hit["onset_s"], 0.4)
        self.assertEqual(hit["delay_s"], hit["decision_s"] - 0.5)
        self.assertGreater(hit["decision_s"], self.clip["events"][0]["end_s"])

    def test_lost_track_or_missing_pose_breaks_history_but_drop_skips_observe(self):
        frames = _fall_frames()
        for kind in ("absent", "pose", "drop", "fragment", "gap"):
            with self.subTest(kind=kind):
                self.trace["frames"] = f = deepcopy(frames)
                if kind == "absent":
                    f[5]["tracks"] = {}
                elif kind == "pose":
                    f[5]["tracks"]["1"]["pose"] = None
                elif kind == "drop":
                    f[5]["tracks"]["1"].update(pose=None, dropped=True)
                elif kind == "fragment":
                    for frame in f[5:]:
                        frame["tracks"]["2"] = frame["tracks"].pop("1")
                else:
                    del f[5:9]
                decisions, misses, coverage = self.replay()
                self.assertEqual(len(decisions), int(kind == "drop"))
                self.assertEqual(len(misses), int(kind != "drop"))
                self.assertEqual(
                    coverage["frames_without_track"], int(kind == "absent")
                )
                self.assertEqual(coverage["dropped_crops"], int(kind == "drop"))
                self.assertEqual(coverage["missing_pose"], int(kind == "pose"))

    def test_missing_people_and_unusable_poses_not_silently_excluded(self):
        self.clip["people"] += ["undetected", "untracked", "hidden", "masked"]
        self.clip["events"] += [
            _label("undetected", person_detected_during_event=False),
            _label("untracked"),
            _label("hidden", occluded=True),
            _label("masked", occluded=True),
        ]
        for frame in self.trace["frames"]:
            frame["tracks"]["2"] = {
                "person_id": "hidden",
                "dropped": False,
                "pose": None,
            }
            masked = deepcopy(frame["tracks"]["1"]["pose"])
            masked["valid_mask"] = [False] * 17
            frame["tracks"]["3"] = {
                "person_id": "masked",
                "dropped": False,
                "pose": masked,
            }
        decisions, misses, coverage = self.replay()
        self.assertEqual(len(decisions), 1)
        self.assertEqual(
            [(m["person"], m["reason"]) for m in misses],
            [
                ("undetected", "no_person_detection"),
                ("untracked", "no_associated_track"),
                ("hidden", "no_usable_geometry"),
                ("masked", "no_usable_geometry"),
            ],
        )
        self.assertEqual(coverage["tracked_samples"], 3 * len(self.trace["frames"]))

    def test_label_context_beats_grace_and_duplicate_alert_is_not_another_hit(self):
        frames = self.trace["frames"]
        for frame in frames:
            frame["tracks"]["2"] = deepcopy(frame["tracks"]["1"])
        decisions, misses, _ = self.replay()
        self.assertEqual([d["outcome"] for d in decisions], ["matched", "false_alert"])
        self.assertEqual(misses, [])
        for label in ("sitting", "bending", "lying_down", "ordinary", "ambiguous"):
            with self.subTest(label=label):
                self.clip["events"] = [
                    _label(),
                    _label(label=label, onset=1.25, end=2.4),
                ]
                decisions, misses, _ = self.replay()
                expected = (
                    "ignored_ambiguous" if label == "ambiguous" else "false_alert"
                )
                self.assertEqual([d["outcome"] for d in decisions], [expected] * 2)
                self.assertEqual([d["context"] for d in decisions], [label] * 2)
                self.assertEqual(len(misses), 1)

    def test_identity_switch_is_not_oracle_split_or_credited_to_either_person(self):
        self.clip["people"].append("second")
        self.clip["events"].append(_label("second"))
        for frame in self.trace["frames"][4:]:
            frame["tracks"]["1"]["person_id"] = "second"
        decisions, misses, _ = self.replay()
        self.assertEqual(len(misses), 2)
        self.assertEqual(
            (decisions[0]["outcome"], decisions[0]["person"]), ("false_alert", None)
        )

    def test_synthetic_report_and_cli_never_claim_accuracy(self):
        lock = self.write_inputs()
        with redirect_stdout(io.StringIO()) as output:
            code = ev.main(["--manifest", str(self.path), "--manifest-sha256", lock])
        self.assertEqual(code, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "unvalidated")
        self.assertEqual(report["reason"], "synthetic_functional_check_only")
        self.assertEqual(report["manifest_sha256"], lock)
        self.assertGreater(report["coverage"]["positive"], 0)
        self.assertEqual(
            report["event_coverage_by_label"]["fall"],
            {
                "total": 1,
                "primary_person_detected": 1,
                "associated_track": 1,
                "usable_geometry": 1,
            },
        )
        for key in (
            "precision",
            "recall",
            "false_alerts_per_camera_hour",
            "meets_locked_targets",
        ):
            self.assertNotIn(key, report)

    def test_metrics_arithmetic_undefined_cases_and_all_frozen_gates(self):
        # Test arithmetic on counts, not the accuracy of fixture geometry.
        targets = ev.Targets.model_validate(self.manifest["targets"])
        labels = Counter(
            ["fall", "fall", "sitting", "bending", "lying_down", "ordinary"]
        )
        hits = [
            {"outcome": "matched", "delay_s": 1},
            {"outcome": "matched", "delay_s": 2},
        ]
        good = ev._metrics(targets, 3600, labels, 1, hits, [], set(labels))
        self.assertTrue(good["meets_locked_targets"])
        fail = ev._metrics(
            targets,
            1800,
            labels,
            0,
            [
                {"outcome": "matched", "delay_s": 3},
                {"outcome": "false_alert"},
                {"outcome": "ignored_ambiguous"},
            ],
            [{"reason": "no_person_detection"}],
            {"fall"},
        )
        self.assertEqual(
            (fail["precision"], fail["recall"], fail["false_alerts_per_camera_hour"]),
            (0.5, 0.5, 2),
        )
        self.assertEqual(
            (fail["false_negatives"], fail["p95_decision_delay_s"]), (1, 3)
        )
        self.assertTrue(fail["checks"]["fall_count"])
        for check in (
            "precision",
            "recall",
            "decision_delay",
            "false_alert_rate",
            "occluded_falls",
            "observed_negative_controls",
            "camera_hours",
        ):
            self.assertFalse(fail["checks"][check])
        empty = ev._metrics(targets, 3600, Counter(), 0, [], [], set())
        self.assertFalse(empty["meets_locked_targets"])
        self.assertEqual(set(empty["missing_required_labels"]), ev.REQUIRED_LABELS)
        for key in ("precision", "recall", "p95_decision_delay_s"):
            self.assertIsNone(empty[key])

    def test_manifest_candidate_trace_path_and_digest_fail_closed(self):
        frozen = self.write_inputs()
        self.manifest["targets"]["min_falls"] = 1
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Frozen manifest"):
            ev.evaluate(self.path, frozen)
        (self.root / "pose.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Trace checksum"):
            ev.evaluate(self.path, self.write_manifest())
        self.clip["trace_file"] = "../escape.json"
        with self.assertRaisesRegex(ValueError, "outside dataset"):
            ev.evaluate(self.path, self.write_manifest())
        for key in ("candidate_version", "candidate_sha256", "pose_sha256"):
            with self.subTest(key=key):
                original = self.manifest[key]
                self.manifest[key] = "1" * 64
                with self.assertRaisesRegex(ValueError, "Candidate implementation"):
                    ev.evaluate(self.path, self.write_manifest())
                self.manifest[key] = original

    def test_cadence_order_and_detector_annotations_are_validated(self):
        for kind in (
            "not_5hz",
            "same_bucket",
            "out_of_order",
            "outside",
            "not_from_start",
            "false_detector_miss",
            "dropped_pose",
        ):
            with self.subTest(kind=kind):
                self.trace["sample_hz"] = 5
                self.trace["frames"] = f = _fall_frames()
                self.clip["events"][0]["person_detected_during_event"] = True
                if kind == "not_5hz":
                    self.trace["sample_hz"] = 10
                elif kind == "same_bucket":
                    f[1]["time_s"] = 0.19
                elif kind == "out_of_order":
                    f[3], f[4] = f[4], f[3]
                elif kind == "outside":
                    f[-1]["time_s"] = 2.6
                elif kind == "not_from_start":
                    del f[0]
                elif kind == "false_detector_miss":
                    self.clip["events"][0]["person_detected_during_event"] = False
                else:
                    f[0]["tracks"]["1"]["dropped"] = True
                with self.assertRaises(ValueError):
                    self.replay()

    def test_inventory_exposure_and_heldout_only_reads(self):
        other = {
            **self.clip,
            "id": "training",
            "clip_sha256": "a" * 64,
            "trace_file": "absent.json",
            "trace_sha256": "b" * 64,
        }
        self.manifest["clips"].append(other)
        with self.assertRaisesRegex(ValueError, "Overlapping camera exposure"):
            self.replay()
        other.update(camera="other", session="other", split="train")
        with self.assertRaisesRegex(ValueError, "Cross-split leakage"):
            self.replay()
        other.update(people=[], events=[])
        report = ev.evaluate(self.path, self.write_inputs())
        self.assertEqual(report["heldout_clips"], 1)
