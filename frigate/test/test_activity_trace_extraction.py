"""Upload-trace extraction tests with synthetic frames and observations."""

import unittest
from unittest.mock import Mock

import numpy as np

from frigate.data_processing.common.fall_detection.contracts import PoseSample
from frigate.data_processing.common.fall_detection.trace_extraction import (
    ResearchClip,
    extract,
)
from frigate.jobs.activity_clip import FileDetections


class TestTraceExtraction(unittest.TestCase):
    def test_fragments_unmatched_frames_overlap_and_observed_pose_loss(self):
        entry = ResearchClip(
            clip_file="fixture.mp4",
            clip_sha256="a" * 64,
            citation="unit test",
            license="test only",
            associations={"7:0": "manually-associated"},
        )
        tracker, estimator = Mock(), Mock()
        box = (5, 5, 20, 20)
        tracker.update.side_effect = [
            FileDetections(boxes, ())
            for boxes in ({"7": box}, {"7": box, "8": box}, {"7": box}, {}, {"7": box})
        ]

        def pose(sample):
            if sample.source_time_s != 0:
                return None
            return PoseSample(
                source_kind="upload",
                source_id=sample.source_id,
                track_id=sample.track_id,
                source_time_s=0,
                joints_xy_px=((1, 2),) * 17,
                valid_mask=(True,) * 17,
                confidences=(0.9,) * 17,
            )

        estimator.estimate.side_effect = pose
        rgb = np.zeros((32, 32, 3), np.uint8)
        slip, fall = extract(
            entry, ((i / 5, 1, rgb) for i in range(5)), tracker, estimator
        )
        self.assertEqual(estimator.estimate.call_count, 3)
        self.assertEqual(len(fall.frames), 5)
        self.assertTrue(fall.frames[1].tracks["7:0"].dropped)
        self.assertFalse(fall.frames[2].tracks["7:0"].dropped)
        self.assertEqual(fall.frames[3].tracks, {})
        self.assertIsNone(fall.frames[4].tracks["7:4"].person_id)
        by_track = {t.id: t for t in slip.tracks}
        self.assertEqual(by_track["7:0"].person_id, "manually-associated")
        self.assertEqual([f.time_s for f in by_track["7:0"].frames], [0, 0.4])
        self.assertIsNotNone(by_track["7:0"].frames[0].pose)
        self.assertIsNone(by_track["7:0"].frames[1].pose)
        self.assertEqual(by_track["8:1"].frames, [])

    def test_unknown_annotation_track_is_not_silently_accepted(self):
        entry = ResearchClip(
            clip_file="fixture.mp4",
            clip_sha256="a" * 64,
            citation="fixture",
            license="test only",
            associations={"1:0": "p"},
        )
        tracker = Mock()
        tracker.update.return_value = FileDetections({}, ())
        with self.assertRaisesRegex(ValueError, "unobserved"):
            extract(entry, [(0, 1, np.zeros((4, 4, 3), np.uint8))], tracker, Mock())
