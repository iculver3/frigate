"""Tests for camera monitoring notification authorization."""

import queue
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from frigate.comms.webpush import WebPushClient


class TestCameraMonitoringNotifications(unittest.TestCase):
    def test_send_camera_monitoring_filters_by_camera_access(self):
        client = WebPushClient.__new__(WebPushClient)
        client.config = SimpleNamespace(
            cameras={"front_door": SimpleNamespace(friendly_name=None)}
        )
        client.web_pushers = {"allowed": [], "denied": []}
        client._user_has_camera_access = lambda user, camera: user == "allowed"
        client.check_registrations = MagicMock()
        client.cleanup_registrations = MagicMock()
        client.send_push_notification = MagicMock()

        client.send_camera_monitoring(
            {"camera": "front_door", "message": "Monitoring condition met"}
        )

        self.assertEqual(client.send_push_notification.call_count, 1)
        self.assertEqual(
            client.send_push_notification.call_args.kwargs["user"], "allowed"
        )

    def test_queue_rechecks_current_access_before_sending(self):
        client = WebPushClient.__new__(WebPushClient)
        client.stop_event = MagicMock()
        client.stop_event.is_set.side_effect = [False, True]
        client.config = SimpleNamespace(auth=SimpleNamespace(enabled=True))
        client.claim_headers = {}
        client.notification_queue = queue.Queue()
        pusher = MagicMock()
        pusher.subscription_info = {"endpoint": "https://push.example/sub"}
        client.web_pushers = {"alice": [pusher]}
        client.check_registrations = MagicMock()
        client._user_has_camera_access = MagicMock(return_value=False)
        client.send_push_notification(
            "alice", {}, "Alert", "Motion", camera="front_door"
        )
        with (
            patch("frigate.comms.webpush.User.select"),
            patch("frigate.comms.webpush._build_web_pushers", return_value=[pusher]),
        ):
            client._process_notifications()
        client._user_has_camera_access.assert_called_once_with("alice", "front_door")
        pusher.send.assert_not_called()
