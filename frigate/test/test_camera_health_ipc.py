"""Tests for the private recorder and watchdog input boundary."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from frigate.comms.dispatcher import Dispatcher
from frigate.const import UPDATE_CAMERA_HEALTH


class TestHealthIPC(unittest.TestCase):
    def setUp(self):
        self.dispatcher = Dispatcher.__new__(Dispatcher)
        self.dispatcher.alert_rules = MagicMock()
        self.dispatcher.publish = MagicMock()
        self.camera = MagicMock(enabled=True)
        self.camera.record.stream_enabled.side_effect = lambda stream: stream == "main"
        self.dispatcher.config = SimpleNamespace(cameras={"door": self.camera})

    def test_trusted_worker_only(self):
        payload = ["door", "watchdog", "detect", "online"]
        self.dispatcher._receive_external(UPDATE_CAMERA_HEALTH, payload)
        self.dispatcher._receive_external("door/status/detect", "offline")
        self.dispatcher.alert_rules.enqueue_health.assert_not_called()
        self.dispatcher._receive(UPDATE_CAMERA_HEALTH, payload)
        self.dispatcher.alert_rules.enqueue_health.assert_called_once_with(*payload)
        self.dispatcher.publish.assert_called_once_with(
            "door/status/detect", "offline", retain=False
        )

    def test_disabled_removed_or_invalid_inputs_are_not_incidents(self):
        for payload in (
            ["door", "storage", "detect", "online"],
            ["door", "storage", "sub", "offline"],
            ["unknown", "watchdog", "main", "online"],
            ["door", "watchdog", "main", "unknown"],
            ["door", "public", "main", "offline"],
            {"camera": "door"},
        ):
            self.dispatcher._receive(UPDATE_CAMERA_HEALTH, payload)
        self.camera.enabled = False
        self.dispatcher._receive(
            UPDATE_CAMERA_HEALTH, ["door", "storage", "main", "offline"]
        )
        self.dispatcher.alert_rules.enqueue_health.assert_not_called()
        self.dispatcher._receive(
            UPDATE_CAMERA_HEALTH, ["door", "watchdog", "sub", "disabled"]
        )
        self.dispatcher.alert_rules.enqueue_health.assert_called_once_with(
            "door", "watchdog", "sub", "disabled"
        )
