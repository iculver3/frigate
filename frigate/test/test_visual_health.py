"""Synthetic visual-health tests. No cameras or capture processes are required."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from frigate.alert_rules.visual_health import (
    VisualHealthTracker,
    VisualObservation,
    VisualSample,
    sample_visual_health,
)
from frigate.const import ALERT_FRAME_MAX_AGE


def scene(seed: int = 1) -> np.ndarray:
    source = np.random.default_rng(seed).integers(30, 180, (96, 160), dtype=np.uint8)
    return cv2.GaussianBlur(source, (3, 3), 0)


def camera(gray: np.ndarray) -> SimpleNamespace:
    height, width = gray.shape
    return SimpleNamespace(
        camera_config=SimpleNamespace(
            enabled=True,
            onvif=SimpleNamespace(host="", autotracking=SimpleNamespace(enabled=False)),
        ),
        current_frame_lock=threading.Lock(),
        current_frame_time=100.0,
        _current_frame=np.vstack([gray, np.full((height // 2, width), 200, np.uint8)]),
    )


class TestVisualSample(unittest.TestCase):
    def test_luma_only_bounded_detached_and_resized_outside_lock(self):
        state = camera(np.full((1080, 1920), 40, np.uint8))
        resize = cv2.resize

        def checked_resize(*args, **kwargs):
            self.assertFalse(state.current_frame_lock.locked())
            return resize(*args, **kwargs)

        with patch.object(cv2, "resize", side_effect=checked_resize):
            sample = sample_visual_health(state, 101)
        self.assertEqual(sample.source_shape, (1080, 1920))
        self.assertEqual(sample.gray.shape, (96, 160))
        self.assertTrue(sample.fixed_view)
        state._current_frame.fill(0)
        self.assertTrue(np.all(sample.gray == 40))

    def test_missing_stale_future_disabled_and_invalid_frames_are_not_sampled(self):
        state = camera(scene())
        for stamp in (99, 100 + ALERT_FRAME_MAX_AGE, float("nan")):
            self.assertIsNone(sample_visual_health(state, stamp))
        state.camera_config.enabled = False
        self.assertIsNone(sample_visual_health(state, 100))
        state.camera_config.enabled = True
        state.current_frame_time = 0
        self.assertIsNone(sample_visual_health(state, 0))
        state.current_frame_time = 100
        for source in (
            np.empty((0, 0), np.uint8),
            np.empty((100, 100), np.uint8),
            np.empty((144, 160, 3), np.uint8),
            np.empty((144, 160), np.float32),
        ):
            state._current_frame = source
            self.assertIsNone(sample_visual_health(state, 100))

    def test_manual_onvif_and_autotracking_views_are_not_fixed(self):
        state = camera(scene())
        for host, auto in (("camera.local", False), ("", True)):
            state.camera_config.onvif.host = host
            state.camera_config.onvif.autotracking.enabled = auto
            self.assertFalse(sample_visual_health(state, 100).fixed_view)


class TestVisualHealth(unittest.TestCase):
    def setUp(self):
        self.tracker = VisualHealthTracker()
        self.view = scene()
        self.blank = np.full_like(self.view, 30)
        self.shift = np.roll(self.view, (4, -8), axis=(0, 1))
        self.stamp = 100.0
        self.mono = 0.0

    def observe(self, gray, *, dt=2, wall_dt=None, fixed=True, shape=(1080, 1920)):
        self.mono += dt
        self.stamp += dt if wall_dt is None else wall_dt
        return self.tracker.update(
            VisualSample(self.stamp, shape, gray, fixed), self.mono
        )

    def establish(self):
        self.assertEqual(self.observe(self.view), VisualObservation())
        self.assertEqual(self.observe(self.view), VisualObservation(stream_frozen=True))

    def test_movement_requires_background_consensus_and_persists_until_return(self):
        self.establish()
        for _ in range(10):
            obs = self.observe(self.shift)
            self.assertTrue(obs.camera_moved)
            self.assertFalse(obs.camera_obstructed)
        self.assertFalse(self.observe(self.view).camera_moved)
        self.assertFalse(self.observe(scene(2)).camera_moved)

    def test_sustained_loss_of_detail_and_recovery(self):
        self.establish()
        for _ in range(10):
            obs = self.observe(self.blank)
            self.assertTrue(obs.camera_obstructed)
            self.assertFalse(obs.camera_moved)
        self.assertFalse(self.observe(self.view).camera_obstructed)

    def test_local_moving_foreground_is_not_camera_displacement_or_obstruction(self):
        self.establish()
        for left in range(0, 100, 5):
            view = self.view.copy()
            view[8:88, left : left + 60] = self.shift[8:88, left : left + 60]
            self.assertEqual(self.observe(view), VisualObservation())

    def test_offset_and_gain_changes_preserving_scene_are_not_tampering(self):
        self.establish()
        for view in (self.view + 52, self.view // 6 + 130):
            self.assertEqual(self.observe(view), VisualObservation())

    def test_flat_or_changing_scene_does_not_establish_reference(self):
        self.observe(self.blank)
        for view in (self.blank, self.view, self.shift, self.blank):
            obs = self.observe(view)
            self.assertFalse(obs.camera_obstructed or obs.camera_moved)

    def test_ambiguous_matches_in_periodic_scene_do_not_imply_displacement(self):
        tile = self.view[:8, :8]
        repetitive = np.tile(tile, (12, 20))
        self.observe(repetitive)
        self.observe(repetitive)
        self.assertFalse(self.observe(np.roll(repetitive, 4, axis=1)).camera_moved)

    def test_camera_isolation_and_deliberate_rebaseline(self):
        self.establish()
        self.assertTrue(self.observe(self.shift).camera_moved)
        self.tracker = VisualHealthTracker()
        self.observe(self.shift)
        self.assertFalse(self.observe(self.shift).camera_moved)
        self.assertTrue(self.observe(self.view).camera_moved)

    def test_ptz_exclusion_rebaselines_on_return_to_fixed_view(self):
        self.establish()
        self.assertEqual(self.observe(self.shift, fixed=False), VisualObservation())
        self.assertTrue(self.observe(self.shift, fixed=False).stream_frozen)
        self.assertFalse(self.observe(self.shift).camera_moved)
        self.assertFalse(self.observe(self.shift).camera_moved)
        self.assertTrue(self.observe(self.view).camera_moved)

    def test_duplicate_frame_missing_samples_and_gaps_break_runs(self):
        self.establish()
        for kwargs in (
            {"wall_dt": 0},
            {"wall_dt": -1},
            {"dt": 0, "wall_dt": 2},
            {"dt": ALERT_FRAME_MAX_AGE, "wall_dt": 2},
            {"wall_dt": ALERT_FRAME_MAX_AGE},
            {"shape": (720, 1280)},
        ):
            self.assertEqual(self.observe(self.view, **kwargs), VisualObservation())
            self.observe(self.view)
        self.tracker.update(None, self.mono)
        self.assertEqual(self.observe(self.blank), VisualObservation())

    def test_small_drifting_changes_do_not_accumulate_a_freeze(self):
        self.establish()
        changing = self.view.copy()
        changing[:8, :8] += 1
        self.assertTrue(self.observe(changing.copy()).stream_frozen)
        for _ in range(3):
            changing[:8, :8] += 1
            obs = self.observe(changing.copy())
        self.assertFalse(obs.stream_frozen)
