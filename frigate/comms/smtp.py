"""Deliver text-only notifications using private SMTP or SendGrid settings."""

import logging
import queue
import smtplib
import ssl
import threading
from dataclasses import dataclass
from email.message import EmailMessage
from multiprocessing.synchronize import Event
from pathlib import Path

import requests
from dotenv import dotenv_values

logger = logging.getLogger(__name__)


@dataclass(frozen=True, repr=False)
class SmtpSettings:
    host: str
    port: int
    username: str
    password: str
    sender: str

    def send(self, recipient: str, title: str, body: str) -> None:
        """Authenticate only over verified TLS; never fall back to plaintext."""
        message = EmailMessage()
        message["From"] = self.sender
        recipients = [address.strip() for address in recipient.split(",")]
        message["To"] = (
            recipients[0] if len(recipients) == 1 else "undisclosed-recipients:;"
        )
        message["Subject"] = title
        message.set_content(body)
        context = ssl.create_default_context()
        if self.port == 465:
            client = smtplib.SMTP_SSL(self.host, self.port, timeout=10, context=context)
        else:
            client = smtplib.SMTP(self.host, self.port, timeout=10)
        with client:
            if self.port != 465:
                client.starttls(context=context)
            client.login(self.username, self.password)
            refused = client.send_message(
                message, from_addr=self.sender, to_addrs=recipients
            )
            if refused:
                logger.warning("SMTP refused delivery to %d recipient(s)", len(refused))


@dataclass(frozen=True, repr=False)
class SendGridSettings:
    api_key: str
    sender: str

    def send(self, recipient: str, title: str, body: str) -> None:
        """Submit one private personalization per recipient without following redirects."""
        response = requests.post(
            "https://api.sendgrid.com/v3/mail/send",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "from": {"email": self.sender},
                "personalizations": [
                    {"to": [{"email": address.strip()}]}
                    for address in recipient.split(",")
                ],
                "subject": title,
                "content": [{"type": "text/plain", "value": body}],
            },
            timeout=10,
            allow_redirects=False,
        )
        if response.status_code != 202:
            logger.warning(
                "SendGrid did not accept notification (HTTP %d)", response.status_code
            )


def load_mail_settings(path: Path) -> SmtpSettings | SendGridSettings | None:
    """Load one provider without exporting credentials or logging their values."""
    try:
        with path.open() as stream:
            values = dotenv_values(stream=stream, interpolate=False)
        provider = values.get("EMAIL_PROVIDER", "smtp")
        if provider == "sendgrid":
            key, sender = (
                values.get("SENDGRID_API_KEY"),
                values.get("SENDGRID_FROM_EMAIL"),
            )
            if not key or not sender:
                raise ValueError
            return SendGridSettings(key, sender)
        port = int(values.get("SMTP_TLS_PORT") or values.get("SMTP_PORT") or "0")
        host, user, password, sender = (
            values.get(k)
            for k in ("SMTP_HOST", "SMTP_USERNAME", "SMTP_PASSWORD", "SMTP_FROM_EMAIL")
        )
        if provider != "smtp" or not (
            host and user and password and sender and 0 < port < 65536
        ):
            raise ValueError
        return SmtpSettings(host, port, user, password, sender)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("Mail settings unavailable or invalid; email disabled")
        return None


class SmtpWorker(threading.Thread):
    """Isolate slow or unavailable mail servers from camera and push processing."""

    def __init__(
        self, settings: SmtpSettings | SendGridSettings, stop_event: Event
    ) -> None:
        super().__init__(name="smtp_notifications", daemon=True)
        self.settings = settings
        self.stop_event = stop_event
        self.messages: queue.Queue[tuple[str, str, str]] = queue.Queue(maxsize=64)

    def enqueue(self, recipient: str, title: str, body: str) -> bool:
        """Drop excess messages instead of blocking the dispatcher."""
        try:
            self.messages.put_nowait((recipient, title, body))
            return True
        except queue.Full:
            logger.warning("Email queue full; dropping notification")
            return False

    def run(self) -> None:
        """Send queued notifications, keeping SMTP server replies out of logs."""
        while not self.stop_event.is_set():
            try:
                message = self.messages.get(timeout=1)
            except queue.Empty:
                continue
            try:
                self.settings.send(*message)
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("Email notification failed (%s)", type(exc).__name__)
