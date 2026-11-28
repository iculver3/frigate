"""Functional checks on synthetic geometry and injected model outputs, not accuracy."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from frigate.data_processing.common.fall_detection.contracts import (
    Assessment,
    PoseSample,
    SourceKey,
    TrackSample,
)
from frigate.data_processing.common.fall_detection.engine import PoseActivityEngine
from frigate.data_processing.common.fall_detection.live_classifier import (
    ExperimentalLiveFallClassifier,
)
from frigate.data_processing.common.fall_detection.model import (
    RtmoPoseEstimator,
    load_pose_estimator,
)
from frigate.data_processing.common.fall_detection.temporal import (
    FallClassifier,
    UploadShadowFallClassifier,
    body,
)


def sample(t=0.0, **changes):
    return replace(
        TrackSample(
            source_kind="upload",
            source_id="synthetic",
            track_id="1",
            source_time_s=t,
            box_xyxy_px=(0, 0, 100, 200),
            crop_to_frame_transform=(1, 0, 0, 0, 1, 0),
            crop=np.zeros((200, 100, 3), np.uint8),
        ),
        **changes,
    )


def pose(s, posture):
    # Shoulder, hip, knee and ankle centers in full frame coordinates.
    geoms = {
        "up": ((50, 30), (50, 60), (50, 85), (50, 110)),
        "moving": ((44, 60), (65, 83), (65, 95), (55, 110)),
        "down": ((40, 103), (70, 105), (95, 107), (120, 106)),
        "bent": ((35, 67), (65, 65), (65, 85), (70, 109)),
        "seated": ((50, 53), (48, 80), (74, 82), (75, 110)),
        "kneeling": ((50, 48), (50, 78), (50, 104), (76, 104)),
    }
    points = [(0.0, 0.0)] * 17
    mask = [False] * 17
    for i, (x, y) in zip((5, 11, 13, 15), geoms[posture]):
        points[i : i + 2] = [(x - 2, y), (x + 2, y)]
        mask[i : i + 2] = [True, True]
    return PoseSample(
        source_kind=s.source_kind,
        source_id=s.source_id,
        track_id=s.track_id,
        source_time_s=s.source_time_s,
        joints_xy_px=tuple(points),
        confidences=tuple(float(m) for m in mask),
        valid_mask=tuple(mask),
    )


FALL = [
    (0, "up"),
    (0.19, "up"),
    (0.41, "up"),
    (0.64, "moving"),
    (0.86, "down"),
    (1.09, "down"),
    (1.31, "down"),
    (1.49, "down"),
]


class TestPoseAdapter(unittest.TestCase):
    def setUp(self):
        self.runner = Mock()
        self.model = RtmoPoseEstimator(self.runner)
        # Odd-sized crop. A 90 degree affine changes the axes of boxes and joints.
        self.sample = sample(
            crop=np.full((103, 51, 3), [37, 8, 55], np.uint8),
            crop_to_frame_transform=(0, -2, 300, 3, 0, 10),
            box_xyxy_px=(94, 10, 300, 163),
        )
        self.rw = round(51 * 640 / 103)
        self.boxes = np.float32([[[0, 0, self.rw, 640, 0.95]]])
        self.joints = np.tile([self.rw / 2, 160, 0.8], (1, 1, 17, 1))
        self.runner.run.return_value = [self.boxes, self.joints]

    def test_letterbox_affine_rgb_and_validity(self):
        self.joints[0, 0, 1:4] = [(400, 160, 0.9), (15, 25, 0.1), (np.nan, 40, np.nan)]
        out = self.model.estimate(self.sample)
        self.assertEqual(out.key, self.sample.key)
        self.assertEqual(out.source_time_s, self.sample.source_time_s)
        np.testing.assert_allclose(out.joints_xy_px[0], (248.5, 86.5))
        self.assertEqual(out.valid_mask[:4], (True, False, False, False))
        self.assertTrue(np.isfinite(out.confidences).all())
        (inputs,) = self.runner.run.call_args.args
        tensor = inputs["input"]
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_array_equal(tensor[0, :, 0, 0], (37, 8, 55))
        np.testing.assert_array_equal(tensor[0, :, 0, self.rw], (114, 114, 114))
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertFalse(np.shares_memory(tensor, self.sample.crop))

    def test_association_not_confidence_order(self):
        self.boxes[0, 0, -1] = 0.4
        other = self.boxes.copy()
        other[0, 0] = (0, 0, 15, 40, 0.99)
        self.runner.run.return_value = [
            np.concatenate((other, self.boxes), axis=1),
            np.concatenate((self.joints * 0, self.joints), axis=1),
        ]
        self.assertIsNotNone(self.model.estimate(self.sample))
        other[0, 0] = (1, 2, self.rw - 1, 600, 0.99)
        self.runner.run.return_value[0] = np.concatenate((other, self.boxes), axis=1)
        self.assertIsNone(self.model.estimate(self.sample))

    def test_missing_occluded_padding_and_mismatched_shapes(self):
        self.joints.fill(0)
        self.assertIsNone(self.model.estimate(self.sample))
        self.runner.run.return_value = []
        with self.assertRaises(ValueError):
            self.model.estimate(self.sample)
        self.runner.run.return_value = [self.boxes, self.joints[:, :, :16]]
        with self.assertRaises(ValueError):
            self.model.estimate(self.sample)
        self.runner.reset_mock()
        self.assertIsNone(
            self.model.estimate(replace(self.sample, crop_to_frame_transform=(0,) * 6))
        )
        self.runner.run.assert_not_called()

    def test_unpinned_or_missing_weight_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "missing.onnx"
            with self.assertRaises(ValueError):
                load_pose_estimator(p)
            with p.open("wb") as f:
                f.truncate(39636400)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_pose_estimator(p)


class TestFallEngine(unittest.TestCase):
    def setUp(self):
        self.estimator = Mock()
        self.shadow = Mock(score=FallClassifier().evaluate)
        self.engine = PoseActivityEngine(self.estimator, fall_classifier=self.shadow)

    def observe(self, t, posture, engine=None, **identity):
        s = sample(t, **identity)
        self.estimator.estimate.return_value = pose(s, posture)
        return (engine or self.engine).observe(s)

    def fall(self, engine=None, **identity):
        return [
            incident
            for t, state in FALL
            for incident in self.observe(t, state, engine=engine, **identity).incidents
        ]

    def test_observed_fall_recovery_and_late_in_track(self):
        for i in range(30):
            self.assertFalse(self.observe(i / 5, "up").incidents)
        events = []
        for t, state in FALL:
            events.extend(self.observe(t + 6, state).incidents)
        for t, state in (
            (1.7, "down"),
            (2, "up"),
            (2.2, "up"),
            (2.4, "up"),
            (2.65, "up"),
            (2.88, "up"),
        ):
            events.extend(self.observe(t + 6, state).incidents)
        self.assertEqual([v.status for v in events], ["active", "recovered"])
        self.assertEqual(events[0].incident_id, events[1].incident_id)
        self.assertEqual(events[0].onset_s, 6.41)
        self.assertEqual(events[0].decision_s, 7.49)
        self.assertEqual(events[1].end_s, 8.65)
        self.assertTrue(all(i.action == "possible_fall" for i in events))

    def test_release_gate_and_initial_down(self):
        production = PoseActivityEngine(self.estimator)
        for t, state in FALL:
            result = self.observe(t, state, production)
            self.assertFalse(result.incidents)
        self.assertEqual(
            [a.verdict for a in result.assessments], ["unvalidated", "unavailable"]
        )
        for i in range(31):
            result = self.observe(i / 5, "down")
            self.assertFalse(result.incidents)
        self.assertEqual(body(self.estimator.estimate.return_value).posture, "down")
        self.assertEqual(result.assessments[0].verdict, "insufficient_evidence")

    def test_experimental_live_classifier_rejects_uploads_and_mixed_tracks(self):
        scorer = ExperimentalLiveFallClassifier()
        upload = [pose(sample(t), state) for t, state in FALL]
        live = [replace(p, source_kind="live") for p in upload]
        self.assertEqual(scorer.score(live).verdict, "positive")
        self.assertEqual(FallClassifier().score(live).verdict, "unvalidated")
        for window in (
            [],
            upload,
            [*live[:-1], upload[-1]],
            [*live[:-1], replace(live[-1], track_id="other")],
            [*live[:-1], replace(live[-1], source_id="other")],
        ):
            self.assertEqual(scorer.score(window).verdict, "insufficient_evidence")

    def test_voluntary_motion_and_no_observed_transition(self):
        """Slow or unobserved transitions cannot establish a fall."""
        for series in (
            ["up"] * 5 + ["seated"] * 8,
            ["up"] * 5 + ["bent"] * 8,
            ["up"] * 5 + ["kneeling"] * 8,
            ["up"] * 5 + ["moving"] * 7 + ["down"] * 9,
            ["up"] * 5 + ["down"] * 10,
        ):
            self.engine.reset(SourceKey("upload", "synthetic"))
            for i, state in enumerate(series):
                self.assertFalse(self.observe(i / 5, state).incidents)

    def test_scale_and_frame_translation_invariance(self):
        """Moving/resizing only the crop cannot change a full-frame decision."""
        window = [pose(sample(t), state) for t, state in FALL]
        transformed = [
            replace(
                p,
                joints_xy_px=tuple(
                    (x * 3 + 80, y * 3 + 600) for x, y in p.joints_xy_px
                ),
            )
            for p in window
        ]
        self.assertEqual(
            FallClassifier().evaluate(window), FallClassifier().evaluate(transformed)
        )
        bad = list(window[-1].valid_mask)
        bad[15] = False
        window[-2] = replace(window[-2], valid_mask=tuple(bad))
        self.assertEqual(
            FallClassifier().evaluate(window).verdict, "insufficient_evidence"
        )

    def test_gap_expiry_and_missing_pose_never_recover(self):
        for case in ("expiry", "gap", "missing", "exception"):
            with self.subTest(case=case):
                self.engine.reset(SourceKey("upload", "synthetic"))
                (active,) = self.fall()
                if case == "expiry":
                    result = self.engine.end_track(sample().key)
                elif case == "gap":
                    result = self.observe(10, "up")
                else:
                    self.estimator.estimate.return_value = None
                    if case == "exception":
                        self.estimator.estimate.side_effect = RuntimeError("offline")
                    result = self.engine.observe(sample(1.7))
                    self.estimator.estimate.side_effect = None
                    self.assertEqual(
                        result.assessments[0].verdict,
                        "unavailable"
                        if case == "exception"
                        else "insufficient_evidence",
                    )
                (ended,) = result.incidents
                self.assertEqual(ended.incident_id, active.incident_id)
                self.assertEqual(ended.status, "ended_unobserved")
                self.assertIsNone(ended.end_s)
                self.assertFalse(self.engine.end_track(sample().key).incidents)

    def test_id_and_source_isolation_and_reset(self):
        (incident,) = self.fall()
        for other in (
            {"source_id": "second"},
            {"track_id": "2"},
            {"source_kind": "live"},
        ):
            for t, _ in FALL:
                self.assertFalse(self.observe(t, "down", **other).incidents)
        self.engine.reset(SourceKey("live", "synthetic"))
        (ended,) = self.engine.end_track(sample().key).incidents
        self.assertEqual(ended.incident_id, incident.incident_id)
        self.assertEqual(len(self.fall(source_kind="live")), 1)

    def test_duplicate_invalid_and_out_of_order_before_pose(self):
        self.observe(1, "up")
        calls = self.estimator.estimate.call_count
        for t in (1, 0.9, -1, float("nan"), float("inf")):
            result = self.engine.observe(sample(t))
            self.assertEqual(result.assessments[0].verdict, "insufficient_evidence")
            self.assertFalse(result.incidents)
        self.assertEqual(self.estimator.estimate.call_count, calls)
        self.estimator.estimate.return_value = pose(sample(1.2, track_id="other"), "up")
        self.assertEqual(
            self.engine.observe(sample(1.2)).assessments[0].verdict,
            "insufficient_evidence",
        )

    def test_window_capacity_and_new_track_admission(self):
        slip = Mock()
        slip.score.return_value = Assessment(
            action="possible_slip", verdict="unvalidated", model_version=None
        )
        engine = PoseActivityEngine(
            self.estimator,
            slip_classifier=slip,
            max_tracks=1,
            max_samples=3,
            history_s=0.4,
        )
        for t in (0, 0.2, 0.21, 0.22, 0.23, 0.61, 0.72):
            self.observe(t, "up", engine)
            (window,) = slip.score.call_args.args
            self.assertLessEqual(len(window), 3)
            self.assertLessEqual(t - window[0].source_time_s, 0.4)
        denied = self.observe(0, "up", engine, track_id="new")
        self.assertEqual(denied.assessments[1].verdict, "insufficient_evidence")
        calls = slip.score.call_count
        engine.end_track(sample().key)
        self.observe(0, "up", engine, track_id="new")
        self.assertEqual(slip.score.call_count, calls + 1)

    def test_independent_classifiers_one_pose_per_sample(self):
        slip = Mock()
        engine = PoseActivityEngine(
            self.estimator, fall_classifier=self.shadow, slip_classifier=slip
        )
        slip.score.side_effect = RuntimeError("slip unavailable")
        (fall,) = self.fall(engine)
        self.assertEqual(self.estimator.estimate.call_count, len(FALL))
        self.assertEqual(fall.action, "possible_fall")
        slip.score.side_effect = None
        slip.score.return_value = Assessment(
            action="possible_slip",
            verdict="positive",
            model_version="fixture",
            evidence_score=0.8,
            onset_s=1.6,
        )
        result = self.observe(1.6, "down", engine)
        (separate,) = result.incidents
        self.assertEqual(separate.action, "possible_slip")
        self.assertNotEqual(fall.incident_id, separate.incident_id)
        slip.score.return_value = replace(
            slip.score.return_value, action="possible_fall"
        )
        invalid = self.observe(1.8, "down", engine)
        self.assertEqual(invalid.assessments[1].verdict, "unavailable")
        self.assertFalse(invalid.incidents)

    def test_scorer_retrospective_recovery_cooldown_and_no_cross_trigger(self):
        slip = Mock()
        engine = PoseActivityEngine(
            self.estimator, slip_classifier=slip, cooldown_s=0.5
        )
        negative = Assessment(
            action="possible_slip", verdict="negative", model_version="fixture"
        )
        slip.score.return_value = negative
        self.observe(0, "up", engine)
        self.observe(0.2, "up", engine)
        pos = replace(
            negative, verdict="positive", evidence_score=0.7, onset_s=0, recovery_s=0.2
        )
        slip.score.return_value = pos
        events = self.observe(0.4, "up", engine).incidents
        self.assertEqual([v.status for v in events], ["active", "recovered"])
        self.assertEqual({v.action for v in events}, {"possible_slip"})
        self.assertFalse(self.observe(0.6, "up", engine).incidents)
        slip.score.return_value = replace(pos, onset_s=1.1, recovery_s=None)
        self.assertEqual(len(self.observe(1.1, "up", engine).incidents), 1)
        slip.score.return_value = negative
        self.assertFalse(self.observe(1.3, "up", engine).incidents)

    def test_missing_pose_provider(self):
        """Neither model can give a negative result without an observation."""
        result = PoseActivityEngine().observe(sample())
        self.assertEqual(
            [a.verdict for a in result.assessments], ["unavailable", "unavailable"]
        )

    def test_seated_and_kneeling_are_not_observed_recovery(self):
        """Getting into a seated position is not evidence of standing back up."""
        (active,) = self.fall()
        for i, state in enumerate(["seated"] * 10 + ["kneeling"] * 10):
            self.assertFalse(self.observe(1.7 + i / 5, state).incidents)
        (ended,) = self.engine.end_track(sample().key).incidents
        self.assertEqual(ended.incident_id, active.incident_id)
        self.assertEqual(ended.status, "ended_unobserved")

    def test_fall_outage_does_not_disable_injected_slip_scorer(self):
        fall = Mock()
        fall.score.side_effect = RuntimeError("offline")
        slip = Mock()
        slip.score.return_value = Assessment(
            action="possible_slip",
            verdict="positive",
            model_version="fixture",
            onset_s=0,
            evidence_score=0.7,
        )
        engine = PoseActivityEngine(
            self.estimator, slip_classifier=slip, fall_classifier=fall
        )
        result = self.observe(0, "up", engine)
        self.assertEqual(
            [a.verdict for a in result.assessments], ["unavailable", "positive"]
        )
        self.assertEqual([i.action for i in result.incidents], ["possible_slip"])
        slip.score.reset_mock()
        self.estimator.estimate.return_value = replace(
            pose(sample(0.2), "down"), confidences=(float("nan"),) * 17
        )
        invalid = engine.observe(sample(0.2))
        self.assertTrue(
            all(a.verdict == "insufficient_evidence" for a in invalid.assessments)
        )
        slip.score.assert_not_called()

    def test_explicit_upload_candidates_never_emit_incidents(self):
        engine = PoseActivityEngine(
            self.estimator, fall_classifier=UploadShadowFallClassifier()
        )
        for t, state in FALL:
            result = self.observe(t, state, engine)
            self.assertFalse(result.incidents)
            self.assertNotIn(result.assessments[0].verdict, ("positive", "negative"))
        candidate = result.assessments[0]
        self.assertEqual(candidate.verdict, "unvalidated")
        self.assertEqual(candidate.onset_s, 0.41)
        self.assertGreater(candidate.evidence_score, 0)
        self.assertIsNone(candidate.recovery_s)
        for i in range(10):
            result = self.observe(1.7 + i / 5, "up", engine)
            self.assertFalse(result.incidents)
            self.assertIsNone(result.assessments[0].recovery_s)
        self.assertEqual(result.assessments[0].verdict, "unvalidated")
        self.assertIsNone(result.assessments[0].onset_s)
        self.assertIsNone(result.assessments[0].evidence_score)
        self.assertFalse(engine.end_track(sample().key).incidents)

    def test_shadow_evidence_never_exposed_live_mixed_or_by_default(self):
        shadow = UploadShadowFallClassifier()
        window = [pose(sample(t), state) for t, state in FALL]
        for assessment in (
            FallClassifier().score(window),
            shadow.score([replace(p, source_kind="live") for p in window]),
            shadow.score([replace(window[0], source_kind="live"), *window[1:]]),
            shadow.score([replace(window[0], track_id="another"), *window[1:]]),
        ):
            self.assertEqual(assessment.verdict, "unvalidated")
            self.assertIsNone(assessment.onset_s)
            self.assertIsNone(assessment.evidence_score)
        self.assertEqual(shadow.score(window[:1]).verdict, "insufficient_evidence")
