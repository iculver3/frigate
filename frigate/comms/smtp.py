"""Deliver text-only review alerts using private SMTP settings."""

import logging
import queue
import smtplib
import ssl
import threading
from dataclasses import dataclass
from email.message import EmailMessage
from multiprocessing.synchronize import Event
from pathlib import Path

from dotenv import dotenv_values

logger = logging.getLogger(__name__)


@dataclass(frozen=True, repr=False)
class SmtpSettings:
    host: str
    port: int
    username: str
    password: str
    sender: str

    @classmethod
    def load(cls, path: Path) -> "SmtpSettings | None":
        """Load literal credentials without exporting them or logging their values."""
        try:
            with path.open() as stream:
                values = dotenv_values(stream=stream, interpolate=False)
            port = int(values.get("SMTP_TLS_PORT") or values.get("SMTP_PORT") or "0")
            host, user, password, sender = (
                values.get(key)
                for key in (
                    "SMTP_HOST",
                    "SMTP_USERNAME",
                    "SMTP_PASSWORD",
                    "SMTP_FROM_EMAIL",
                )
            )
            if not (host and user and password and sender and 0 < port < 65536):
                raise ValueError
            return cls(host, port, user, password, sender)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            logger.warning("SMTP settings unavailable or invalid; email disabled")
            return None

    def send(self, recipient: str, title: str, body: str) -> None:
        """Authenticate only over verified TLS; never fall back to plaintext."""
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = recipient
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
            client.send_message(message, from_addr=self.sender, to_addrs=[recipient])


class SmtpWorker(threading.Thread):
    """Isolate slow or unavailable mail servers from camera and push processing."""

    def __init__(self, settings: SmtpSettings, stop_event: Event) -> None:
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
            logger.warning("SMTP queue full; dropping notification")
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
                logger.warning("SMTP notification failed (%s)", type(exc).__name__)
