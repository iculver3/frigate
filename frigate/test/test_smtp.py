"""Verify SMTP configuration and notification behavior without network access."""

import smtplib
import ssl
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from frigate.comms.smtp import SendGridSettings, SmtpSettings, load_mail_settings
from frigate.comms.webpush import WebPushClient
from frigate.config.camera.notification import NotificationConfig


class TestSmtp(TestCase):
    def settings(self, port=587):
        return SmtpSettings(
            "relay.invalid", port, "user", "fixture", "from@example.org"
        )

    def test_settings_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "smtp.env"
            self.assertIsNone(load_mail_settings(path))
            path.write_text("SMTP_PORT=invalid")
            self.assertIsNone(load_mail_settings(path))
            path.write_text(
                "SMTP_HOST=relay.invalid\nSMTP_PORT=465\nSMTP_TLS_PORT=587\n"
                "SMTP_USERNAME=user\nSMTP_PASSWORD='${literal} # value'\n"
                "SMTP_FROM_EMAIL=from@example.org\n"
            )
            settings = load_mail_settings(path)
            self.assertIsInstance(settings, SmtpSettings)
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

    def test_recipient_list_and_single_push_contact(self):
        cfg = NotificationConfig(
            email=" first@example.org, second@example.org, FIRST@example.org "
        )
        self.assertEqual(cfg.email, "first@example.org, second@example.org")
        for value in (
            "first@example.org,",
            "ok@example.org, bad",
            "a@b.com\r\nBcc: b@c.com",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NotificationConfig(email=value)
        client = Mock(claim_headers={}, refresh=0)
        client.config.notifications = cfg
        client.web_pushers = {
            "user": [
                Mock(subscription_info={"endpoint": "https://push.example.org/id"})
            ]
        }
        WebPushClient.check_registrations(client)
        self.assertEqual(
            client.vapid.sign.call_args.args[0]["sub"], "mailto:first@example.org"
        )

    @patch("frigate.comms.smtp.smtplib.SMTP")
    def test_multiple_envelope_recipients_are_not_in_message_headers(self, smtp):
        self.settings().send("first@example.org, second@example.org", "Alert", "Body")
        call = smtp.return_value.send_message.call_args
        self.assertEqual(
            call.kwargs["to_addrs"], ["first@example.org", "second@example.org"]
        )
        self.assertNotIn("first@example.org", call.args[0].as_string())
        self.assertNotIn("second@example.org", call.args[0].as_string())

    @patch("frigate.comms.smtp.requests.post")
    def test_sendgrid_mail_send(self, post):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "smtp.env"
            path.write_text("EMAIL_PROVIDER=sendgrid\nSMTP_HOST=relay.invalid\n")
            self.assertIsNone(load_mail_settings(path))
            path.write_text(
                "EMAIL_PROVIDER=sendgrid\nSENDGRID_API_KEY=fixture\nSENDGRID_FROM_EMAIL=from@example.org\n"
            )
            settings = load_mail_settings(path)
        self.assertIsInstance(settings, SendGridSettings)
        post.return_value.status_code = 202
        settings.send("a@example.org, b@example.org", "Alert", "Body")
        post.assert_called_once_with(
            "https://api.sendgrid.com/v3/mail/send",
            headers={"Authorization": "Bearer fixture"},
            json={
                "from": {"email": "from@example.org"},
                "subject": "Alert",
                "personalizations": [
                    {"to": [{"email": "a@example.org"}]},
                    {"to": [{"email": "b@example.org"}]},
                ],
                "content": [{"type": "text/plain", "value": "Body"}],
            },
            timeout=10,
            allow_redirects=False,
        )
        post.return_value.status_code = 403
        with self.assertLogs("frigate.comms.smtp", level="WARNING") as log:
            settings.send("a@example.org", "Alert", "Body")
        self.assertIn("HTTP 403", log.output[0])
        self.assertNotIn("fixture", str(log.output))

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
