"""Read and configure Amcrest device clocks over ONVIF."""

import asyncio
import ipaddress
import logging
import re
from datetime import UTC, datetime
from time import monotonic
from typing import Literal

from onvif import ONVIFCamera
from onvif.exceptions import ONVIFTimeoutError
from pydantic import AwareDatetime, BaseModel, field_validator

from frigate.config.camera.onvif import OnvifConfig

logger = logging.getLogger(__name__)

CLOCK_TIMEOUT = 12


class CameraClock(BaseModel):
    utc: AwareDatetime | None
    mode: Literal["manual", "ntp"]
    ntp_server: str | None


class ManualClockUpdate(BaseModel, extra="forbid"):
    mode: Literal["manual"]
    utc: AwareDatetime

    @field_validator("utc", mode="before")
    @classmethod
    def parse_utc(cls, value: object) -> datetime:
        """Accept offset-aware ISO strings, not implicit local time or epochs."""
        if not isinstance(value, str):
            raise ValueError("Expected an ISO timestamp with a UTC offset")
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            raise ValueError("A UTC offset is required")
        try:
            return dt.astimezone(UTC)
        except OverflowError as err:
            raise ValueError("UTC timestamp is out of range") from err


def _ntp_host(server: str) -> dict[str, str]:
    try:
        addr = ipaddress.ip_address(server)
    except ValueError:
        name = server.removesuffix(".")
        if (
            not 0 < len(name) <= 253
            or re.fullmatch(r"[0-9.]+", name)
            or not all(
                re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
                for label in name.split(".")
            )
        ):
            raise ValueError("Expected an NTP hostname or IP address") from None
        return {"Type": "DNS", "DNSname": server.lower()}
    if "%" in server:
        raise ValueError("An IPv6 zone identifier is not supported")
    kind = f"IPv{addr.version}"
    return {"Type": kind, f"{kind}Address": str(addr)}


class NtpClockUpdate(BaseModel, extra="forbid"):
    mode: Literal["ntp"]
    ntp_server: str

    @field_validator("ntp_server")
    @classmethod
    def validate_server(cls, value: str) -> str:
        """Accept only a bare DNS hostname, IPv4 address, or IPv6 address."""
        _ntp_host(value)
        return value


class UnsupportedCameraClock(Exception):
    """The configured device is not an Amcrest camera."""


class CameraClockError(Exception):
    """A device operation failed; the message is safe for the API."""


def _clock_state(clock, ntp) -> CameraClock:
    utc = clock.UTCDateTime
    servers = ntp.NTPFromDHCP if ntp.FromDHCP else ntp.NTPManual
    server = None
    if servers:
        host = servers[0]
        field = {"DNS": "DNSname", "IPv4": "IPv4Address", "IPv6": "IPv6Address"}
        server = getattr(host, field[host.Type])
        _ntp_host(server)
    return CameraClock(
        mode=clock.DateTimeType.lower(),
        utc=datetime(
            utc.Date.Year,
            utc.Date.Month,
            utc.Date.Day,
            utc.Time.Hour,
            utc.Time.Minute,
            utc.Time.Second,
            tzinfo=UTC,
        )
        if utc is not None
        else None,
        ntp_server=server,
    )


async def camera_clock(
    config: OnvifConfig, update: ManualClockUpdate | NtpClockUpdate | None = None
) -> CameraClock:
    """Read the selected device, or apply its clock settings and read them back."""
    camera = None
    writing = False
    try:
        async with asyncio.timeout(CLOCK_TIMEOUT):
            camera = ONVIFCamera(
                config.host,
                config.port,
                config.user,
                config.password,
                encrypt=not config.tls_insecure,
                adjust_time=config.ignore_time_mismatch,
                nat_override=True,
            )
            await camera.update_xaddrs()
            service = await camera.create_devicemgmt_service()
            info = await service.GetDeviceInformation()
            if (info.Manufacturer or "").strip().casefold() != "amcrest":
                raise UnsupportedCameraClock
            clock = await service.GetSystemDateAndTime()
            if update is not None:
                if not isinstance(clock.DaylightSavings, bool):
                    raise ValueError("Missing daylight saving setting")
                payload = {
                    "DateTimeType": "Manual" if update.mode == "manual" else "NTP",
                    "DaylightSavings": clock.DaylightSavings,
                }
                if clock.TimeZone is not None:
                    payload["TimeZone"] = clock.TimeZone
                if isinstance(update, ManualClockUpdate):
                    dt = update.utc
                    payload["UTCDateTime"] = {
                        "Date": {"Year": dt.year, "Month": dt.month, "Day": dt.day},
                        "Time": {
                            "Hour": dt.hour,
                            "Minute": dt.minute,
                            "Second": dt.second,
                        },
                    }
                else:
                    writing = True
                    await service.SetNTP(
                        {"FromDHCP": False, "NTPManual": [_ntp_host(update.ntp_server)]}
                    )
                writing = True
                write_started = monotonic()
                await service.SetSystemDateAndTime(payload)
                # A manual adjustment can invalidate the old WS-Security clock offset.
                if config.ignore_time_mismatch:
                    await camera.update_xaddrs()
                    service = await camera.create_devicemgmt_service()
                clock = await service.GetSystemDateAndTime()
                read_elapsed = monotonic() - write_started
            ntp = await service.GetNTP()
            result = _clock_state(clock, ntp)
            if update and result.mode != update.mode:
                raise ValueError("Device did not report the requested clock mode")
            if isinstance(update, ManualClockUpdate):
                if result.utc is None:
                    raise ValueError("Device did not report UTC after the write")
                # ONVIF has second precision, and the device can tick during read-back.
                delta = (result.utc - update.utc).total_seconds()
                if not -2 <= delta <= read_elapsed + 2:
                    raise ValueError("Device did not report the requested UTC")
            if isinstance(update, NtpClockUpdate) and (
                ntp.FromDHCP
                or not result.ntp_server
                or _ntp_host(result.ntp_server.removesuffix("."))
                != _ntp_host(update.ntp_server.removesuffix("."))
            ):
                raise ValueError("Device did not report the requested NTP server")
            return result
    except (UnsupportedCameraClock, TimeoutError):
        raise
    except ONVIFTimeoutError:
        raise TimeoutError from None
    except Exception as err:
        # SOAP/transport errors may include the endpoint or credentials.
        message = (
            "Clock settings may have changed. Read the camera clock before retrying."
            if writing
            else "Unable to read the camera clock."
        )
        raise CameraClockError(message) from err
    finally:
        if camera is not None:
            try:
                async with asyncio.timeout(2):
                    await camera.close()
            except Exception:
                logger.warning("Could not close camera clock connection")
