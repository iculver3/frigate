"""Verify SMTP configuration and notification behavior without network access."""

import smtplib
import ssl
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from frigate.comms.smtp import SmtpSettings
from frigate.comms.webpush import WebPushClient


class TestSmtp(TestCase):
    def settings(self, port=587):
        return SmtpSettings(
            "relay.invalid", port, "user", "fixture", "from@example.org"
        )

    def test_settings_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "smtp.env"
            self.assertIsNone(SmtpSettings.load(path))
            path.write_text("SMTP_PORT=invalid")
            self.assertIsNone(SmtpSettings.load(path))
            path.write_text(
                "SMTP_HOST=relay.invalid\nSMTP_PORT=465\nSMTP_TLS_PORT=587\n"
                "SMTP_USERNAME=user\nSMTP_PASSWORD='${literal} # value'\n"
                "SMTP_FROM_EMAIL=from@example.org\n"
            )
            settings = SmtpSettings.load(path)
            self.assertEqual(settings.port, 587)
            self.assertEqual(settings.password, "${literal} # value")

    @patch("frigate.comms.smtp.smtplib.SMTP")
    def test_starttls_before_login(self, smtp):
        self.settings().send("to@example.org", "Alert", "Front door")
        client = smtp.return_value
        self.assertEqual(
            [call[0] for call in client.method_calls],
            ["starttls", "login", "send_message"],
        )
        self.assertTrue(client.starttls.call_args.kwargs["context"].check_hostname)
        self.assertEqual(
            client.send_message.call_args.kwargs["to_addrs"], ["to@example.org"]
        )
        self.assertIn("Front door", client.send_message.call_args.args[0].get_content())

    @patch("frigate.comms.smtp.smtplib.SMTP")
    def test_no_login_if_tls_fails(self, smtp):
        smtp.return_value.starttls.side_effect = smtplib.SMTPNotSupportedError()
        with self.assertRaises(smtplib.SMTPNotSupportedError):
            self.settings().send("to@example.org", "Alert", "Body")
        smtp.return_value.login.assert_not_called()

    @patch("frigate.comms.smtp.smtplib.SMTP_SSL")
    def test_implicit_tls(self, smtp):
        self.settings(465).send("to@example.org", "Alert", "Body")
        self.assertEqual(
            smtp.call_args.kwargs["context"].verify_mode, ssl.CERT_REQUIRED
        )
        smtp.return_value.login.assert_called_once()
        smtp.return_value.starttls.assert_not_called()

    def test_review_delivery(self):
        client = Mock()
        client.config.notifications.email = "to@example.org"
        client.config.notifications.ttl = "immediate"
        client.config.cameras = {"front": Mock(friendly_name="Front")}
        client._within_cooldown.return_value = False
        client.last_camera_notification_time = {}
        client.web_pushers = {}
        record = dict(
            camera="front",
            id="review1",
            thumb_path="/sample",
            data=dict(objects=["person"], sub_labels=[], zones=[]),
        )
        for state, before, after, expected in (
            ("new", "alert", "alert", 1),
            ("update", "detection", "alert", 1),
            ("new", "detection", "detection", 0),
            ("update", "alert", "alert", 0),
            ("end", "alert", "alert", 0),
        ):
            with self.subTest(state=state, before=before, after=after):
                client.smtp.reset_mock()
                WebPushClient.send_alert(
                    client,
                    {
                        "type": state,
                        "before": dict(record, severity=before),
                        "after": dict(record, severity=after),
                    },
                )
                self.assertEqual(client.smtp.enqueue.call_count, expected)
                if expected:
                    self.assertEqual(
                        client.smtp.enqueue.call_args.args[0], "to@example.org"
                    )
