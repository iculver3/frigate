"""V1 activity-analysis contract tests using synthetic inputs, not model output."""

import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from frigate.data_processing.common.fall_detection.contracts import (
    JOINT_NAMES,
    ActivityIncident,
    Assessment,
    ClipJobAccepted,
    ClipJobResult,
    Coverage,
    PoseSample,
    TrackSample,
)

FIXTURE = Path(__file__).parent / "fixtures" / "activity_analysis" / "v1.json"


class TestActivityAnalysisContracts(unittest.TestCase):
    def test_synthetic_track_and_masked_pose(self) -> None:
        fixture = json.loads(FIXTURE.read_text())
        raw = fixture["track"]
        sample = TrackSample(
            source_kind=raw["source_kind"],
            source_id=raw["source_id"],
            track_id=raw["track_id"],
            source_time_s=raw["source_time_s"],
            box_xyxy_px=tuple(raw["box_xyxy_px"]),
            crop_to_frame_transform=tuple(raw["crop_to_frame_transform"]),
            crop=np.zeros(raw["crop_shape_hwc"], dtype=np.uint8),
        )
        self.assertNotEqual(sample.key, replace(sample, source_kind="live").key)
        window = [
            PoseSample(
                source_kind=sample.source_kind,
                source_id=sample.source_id,
                track_id=sample.track_id,
                source_time_s=frame["source_time_s"],
                joints_xy_px=tuple((x, y) for x, y in frame["joints_xy_px"]),
                confidences=tuple(frame["confidences"]),
                valid_mask=tuple(frame["valid_mask"]),
            )
            for frame in fixture["pose_window"]
        ]
        first, pose = window
        self.assertLess(first.source_time_s, pose.source_time_s)
        self.assertEqual(pose.source_time_s, sample.source_time_s)
        self.assertEqual(pose.key, sample.key)
        self.assertFalse(pose.valid_mask[JOINT_NAMES.index("right_ankle")])
        with self.assertRaises(ValueError):
            replace(pose, joints_xy_px=pose.joints_xy_px[:-1])

    def test_upload_wire_contract(self) -> None:
        fixture = json.loads(FIXTURE.read_text())
        job_id = fixture["track"]["source_id"]
        self.assertEqual(asdict(ClipJobAccepted(id=job_id)), fixture["accepted"])
        result = ClipJobResult(
            id=job_id,
            status="success",
            progress_percent=100,
            classifiers=(
                Assessment(
                    action="possible_fall",
                    verdict="positive",
                    model_version="fixture-fall",
                    evidence_score=0.8,
                    onset_s=0.2,
                ),
                Assessment(
                    action="possible_slip", verdict="unvalidated", model_version=None
                ),
            ),
            coverage=Coverage(seen=3, analyzed=2, dropped=1),
            incidents=(
                ActivityIncident(
                    incident_id="synthetic-incident",
                    source_kind="upload",
                    source_id=job_id,
                    track_id="person-1",
                    action="possible_fall",
                    onset_s=0.2,
                    decision_s=0.4,
                    status="active",
                    evidence_score=0.8,
                    model_version="fixture-fall",
                ),
            ),
        )
        self.assertEqual(json.loads(json.dumps(asdict(result))), fixture["result"])
