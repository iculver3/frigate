"""Functional checks for offline slip training. No fixture measures accuracy."""

import hashlib
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from frigate.data_processing.common.fall_detection import slip_training as training
from frigate.data_processing.common.fall_detection.slip import (
    CandidateSlipModel,
    SlipClassifier,
)
from frigate.data_processing.common.fall_detection.slip_evaluation import (
    REQUIRED_LABELS,
    LabelEvent,
    evaluate,
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestSlipTraining(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.split = self.root / "split.json"
        self.recipe = self.root / "recipe.json"
        self.output = self.root / "candidate"
        clips = []
        labels = sorted(REQUIRED_LABELS)
        for name in ("train", "tune", "heldout"):
            people = [f"{name}-{i}" for i in range(len(labels))]
            tracks = []
            events = []
            for i, (person, label) in enumerate(zip(people, labels, strict=True)):
                frames = []
                for tick in range(6):
                    xy = [[j + i * tick, j * 4] for j in range(17)]
                    frames.append(
                        {
                            "time_s": tick / 5,
                            "pose": {
                                "joints_xy_px": xy,
                                "confidences": [0.9] * 17,
                                "valid_mask": [True] * 17,
                            },
                        }
                    )
                tracks.append({"id": str(i), "person_id": person, "frames": frames})
                events.append(
                    {
                        "person_id": person,
                        "label": label,
                        "onset_s": 0,
                        "end_s": 1.2,
                        "person_detected_during_event": True,
                    }
                )
            clip_digest = digest(name.encode())
            trace = json.dumps(
                {
                    "format": "frigate-slip-trace-v1",
                    "clip_sha256": clip_digest,
                    "tracks": tracks,
                }
            ).encode()
            if name == "heldout":
                self.heldout_trace = trace  # Not accessible to the trainer.
            else:
                (self.root / f"{name}.json").write_bytes(trace)
            clips.append(
                dict(
                    id=name,
                    split=name,
                    camera=name,
                    session=name,
                    people=people,
                    camera_start_s=0,
                    duration_s=2,
                    lighting="test",
                    viewpoint="side",
                    occlusion="none",
                    clip_sha256=clip_digest,
                    trace_file=f"{name}.json",
                    trace_sha256=digest(trace),
                    events=events,
                )
            )
        self.split.write_text(
            json.dumps(
                dict(
                    format="frigate-slip-split-v1",
                    pipeline_version="synthetic-interface-test",
                    data_kind="synthetic",
                    decision_grace_s=0.2,
                    cooldown_s=3,
                    max_gap_s=0.75,
                    max_history_samples=128,
                    history_s=4,
                    clips=clips,
                    targets=dict(
                        min_slips=1,
                        min_precision=0.8,
                        min_recall=0.8,
                        max_false_alerts_per_camera_hour=1,
                        max_p95_delay_s=1,
                    ),
                )
            )
        )
        self.recipe.write_text(
            json.dumps(
                dict(
                    split_sha256=digest(self.split.read_bytes()),
                    sources=[
                        dict(
                            citation="generated fixture",
                            license="test only",
                            attribution="unit test",
                            clip_ids=["train", "tune", "heldout"],
                        )
                    ],
                    weights_license="test only",
                    frames=3,
                    epochs=3,
                    hidden_units=4,
                )
            )
        )

    def smoke(self):
        training.train(self.split, self.recipe, self.output, smoke_test=True)

    def test_rejects_fixture_as_candidate_and_modified_split(self):
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            training.train(self.split, self.recipe, self.output)
        self.split.write_bytes(self.split.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.smoke()
        self.assertFalse(self.output.exists())

    def test_requires_provenance_and_observed_recoveries(self):
        recipe = json.loads(self.recipe.read_text())
        recipe["sources"][0]["clip_ids"].remove("train")
        self.recipe.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, "attributable"):
            self.smoke()
        split = json.loads(self.split.read_text())
        split["clips"][0]["events"] = [
            e for e in split["clips"][0]["events"] if e["label"] != "slip_recovery"
        ]
        self.split.write_text(json.dumps(split))
        recipe["sources"][0]["clip_ids"].append("train")
        recipe["split_sha256"] = digest(self.split.read_bytes())
        self.recipe.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(
            ValueError, "train: no usable windows for slip_recovery"
        ):
            self.smoke()
        self.assertFalse(self.output.exists())

    def test_label_respects_ambiguity_and_event_end(self):
        event = LabelEvent(
            person_id="p",
            label="slip_recovery",
            onset_s=1,
            end_s=2,
            person_detected_during_event=True,
        )
        self.assertEqual(training._label([event], 0, 0.8), "background")
        self.assertEqual(training._label([event], 0.5, 1.2), "slip_recovery")
        self.assertIsNone(training._label([event], 1.8, 2))
        ambiguous = event.model_copy(update={"label": "ambiguous"})
        self.assertIsNone(training._label([ambiguous], 0.5, 1.2))

    def test_rejects_extra_observations_in_same_upload_bucket(self):
        trace_path = self.root / "train.json"
        trace = json.loads(trace_path.read_bytes())
        trace["tracks"][0]["frames"][1]["time_s"] = 0.05
        trace_path.write_text(json.dumps(trace))
        split = json.loads(self.split.read_bytes())
        split["clips"][0]["trace_sha256"] = digest(trace_path.read_bytes())
        self.split.write_text(json.dumps(split))
        recipe = json.loads(self.recipe.read_bytes())
        recipe["split_sha256"] = digest(self.split.read_bytes())
        self.recipe.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, "5 Hz"):
            self.smoke()

    @unittest.skipUnless(
        all(find_spec(n) for n in ("sklearn", "onnx", "onnxruntime")),
        "offline trainer dependencies",
    )
    def test_export_reproducible_and_heldout_never_used_for_training(self):
        self.smoke()
        manifest = self.output / "model.json"
        spec = json.loads(manifest.read_text())
        meta = json.loads((self.output / "training.json").read_text())
        self.assertEqual(meta["status"], "synthetic_functional_check_only")
        self.assertEqual(meta["parity_windows"], 20)
        self.assertEqual(set(meta["window_counts"]), {"train", "tune"})
        self.assertEqual(spec["sample_hz"], 5)
        self.assertIsNone(spec["recovery_min"])
        self.assertEqual(
            spec["artifact_sha256"],
            digest((self.output / spec["artifact_filename"]).read_bytes()),
        )
        model = CandidateSlipModel.load(
            manifest, device="CPU", runner_factory=training._ParityRunner
        )
        with np.load(self.output / "checkpoint.npz", allow_pickle=False) as w:
            x = np.zeros((1, 3, 17, 4), dtype=np.float32)
            logit = (
                np.maximum(0, x.reshape(1, -1) @ w["w0"] + w["b0"]) @ w["w1"] + w["b1"]
            )
            np.testing.assert_allclose(
                model.score_tensor(x)[0], (1 / (1 + np.exp(-logit))).item(), atol=1e-6
            )
        self.assertEqual(SlipClassifier.load(manifest).score(()).verdict, "unvalidated")
        with self.assertRaises(FileExistsError):
            self.smoke()
        second = self.root / "repeat"
        training.train(self.split, self.recipe, second, smoke_test=True)
        self.assertEqual(manifest.read_bytes(), (second / "model.json").read_bytes())
        (self.root / "heldout.json").write_bytes(self.heldout_trace)
        replay = evaluate(self.split, model)
        self.assertNotIn("meets_locked_targets", replay)
        self.assertEqual(replay["heldout_clips"], 1)
