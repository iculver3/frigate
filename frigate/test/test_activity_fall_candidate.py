"""Functional checks on toy arrays only, not a fall accuracy measurement."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from frigate.data_processing.common.fall_detection import fall_candidate as fc
from frigate.data_processing.common.fall_detection.contracts import PoseSample


def _pose(t, drop=0.0):
    xy = [(0, 0)] * 17
    for i, y in ((5, 30), (11, 60), (13, 85), (15, 110)):
        xy[i : i + 2] = [(50 + j, y + drop) for j in (0, 1)]
    return PoseSample(
        source_kind="upload",
        source_id="fixture",
        track_id="t",
        source_time_s=t,
        joints_xy_px=tuple(xy),
        confidences=(1.0,) * 17,
        valid_mask=(True,) * 17,
    )


def _trace(name, moving):
    clip_sha = hashlib.sha256(name.encode()).hexdigest()
    frames = []
    for i in range(8):
        pose = _pose(i / 5, 16 * max(0, i - 2) if moving else 0)
        frames.append(
            {
                "time_s": i / 5,
                "tracks": {
                    "fixture": {
                        "person_id": None,
                        "dropped": False,
                        "pose": {
                            "joints_xy_px": pose.joints_xy_px,
                            "confidences": pose.confidences,
                            "valid_mask": pose.valid_mask,
                        },
                    }
                },
            }
        )
    return {
        "format": "frigate-upload-fall-trace-v1",
        "sample_hz": 5,
        "clip_sha256": clip_sha,
        "frames": frames,
    }


class TestFallCandidate(unittest.TestCase):
    def test_contiguous_upload_tracks_only_and_invariant_to_pixel_scale(self):
        window = [_pose(i / 5, 5 * i) for i in range(5)]
        t, original = fc._features(window)
        mirrored = [
            replace(
                p,
                joints_xy_px=tuple(
                    (400 - 2 * x, 50 + 2 * y) for x, y in p.joints_xy_px
                ),
            )
            for p in window
        ]
        ticks, result = fc._features(mirrored)
        self.assertEqual(ticks, t)
        np.testing.assert_allclose(original, result)
        for bad in (
            [replace(p, source_kind="live") for p in window],
            [*window[:-1], replace(window[-1], track_id="another")],
            [*window[:-1], replace(window[-1], source_time_s=2)],
            [*window[:-1], replace(window[-1], valid_mask=(False,) * 17)],
        ):
            self.assertIsNone(fc._features(bad))

    def test_separate_reproducible_fit_and_control_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bags = []
            for i, (moving, split) in enumerate(
                [(True, "dev-fit"), (False, "dev-fit"), (True, "dev-check")]
            ):
                name = f"fixture{i}"
                trace = _trace(name, moving)
                raw = json.dumps(trace).encode()
                file = root / f"{name}.json"
                if split == "dev-fit":
                    file.write_bytes(raw)
                bags.append(
                    dict(
                        id=name,
                        source="toy-test",
                        citation="fixture",
                        license="fixture",
                        subject=None,
                        category="test",
                        source_label="test",
                        fall=moving,
                        duration_s=1.6,
                        split=split,
                        clip_sha256=trace["clip_sha256"],
                        trace_file=file.name,
                        trace_sha256=hashlib.sha256(raw).hexdigest(),
                    )
                )
            recipe = root / "recipe.json"
            recipe.write_text(
                json.dumps(
                    dict(
                        format="permissioned-development-fall-bags-v1",
                        attribution=["functional fixtures only"],
                        threshold=0.5,
                        regularization_c=1.0,
                        rounds=4,
                        bags=bags,
                    )
                )
            )
            lock = fc._digest(recipe)
            path = root / "model.json"
            report = fc.fit(recipe, lock, path)
            self.assertEqual(report["usable_dev_fit_clips"], 2)
            second = fc.fit(recipe, lock, root / "second.json")
            self.assertEqual(report["weights_sha256"], second["weights_sha256"])
            with self.assertRaises(FileNotFoundError):
                fc.check(recipe, lock, path, report["weights_sha256"])
            file.write_bytes(raw)
            check = fc.check(recipe, lock, path, report["weights_sha256"])
            self.assertEqual([x["id"] for x in check["clips"]], ["fixture2"])
            self.assertTrue(check["clips"][0]["learned"]["alerts"])
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                fc.FallCandidate.load(path, "0" * 64)
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                fc.fit(recipe, "0" * 64, root / "unused.json")
