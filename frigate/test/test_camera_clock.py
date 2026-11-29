"""API and ONVIF contract tests for camera clock configuration."""

import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, call, patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from zeep.exceptions import Fault

from frigate.api.auth import require_admin_by_default
from frigate.api.camera import router
from frigate.config.camera.onvif import OnvifConfig


def _clock(mode="Manual"):
    return NS(
        DateTimeType=mode,
        TimeZone=NS(TZ="EST5EDT,M3.2.0,M11.1.0"),
        DaylightSavings=True,
        UTCDateTime=NS(
            Date=NS(Year=2026, Month=11, Day=1), Time=NS(Hour=6, Minute=2, Second=15)
        ),
    )


class TestCameraClock(unittest.TestCase):
    def setUp(self):
        app = FastAPI(dependencies=[Depends(require_admin_by_default())])
        app.include_router(router)
        self.config = OnvifConfig(
            host="relay.example",
            port=8081,
            user="test",
            password="fixture",
            tls_insecure=True,
            ignore_time_mismatch=True,
        )
        app.frigate_config = NS(
            proxy=NS(separator=","),
            auth=NS(roles={"admin": [], "viewer": []}),
            cameras={"back": NS(onvif=self.config), "front": NS(onvif=OnvifConfig())},
        )
        self.client = self.enterContext(TestClient(app))
        self.admin = {"remote-role": "admin"}
        self.factory = self.enterContext(patch("frigate.util.camera_clock.ONVIFCamera"))
        self.camera = self.factory.return_value
        self.camera.update_xaddrs = AsyncMock()
        self.camera.close = AsyncMock()
        self.device = AsyncMock()
        self.camera.create_devicemgmt_service = AsyncMock(return_value=self.device)
        self.device.GetDeviceInformation.return_value = NS(Manufacturer="Amcrest")
        self.device.GetSystemDateAndTime.return_value = _clock()
        self.device.GetNTP.return_value = NS(FromDHCP=False, NTPManual=[])

    def put(self, payload):
        return self.client.put("/back/clock", headers=self.admin, json=payload)

    def test_admin_required_before_device_access(self):
        for headers in ({}, {"remote-role": "viewer"}):
            with self.subTest(headers=headers):
                self.assertEqual(
                    self.client.get("/back/clock", headers=headers).status_code, 403
                )
                self.assertEqual(
                    self.client.put(
                        "/back/clock",
                        headers=headers,
                        json={"mode": "ntp", "ntp_server": "pool.test"},
                    ).status_code,
                    403,
                )
        self.factory.assert_not_called()

    def test_only_selected_configured_camera_is_used(self):
        self.assertEqual(
            self.client.get("/missing/clock", headers=self.admin).status_code, 404
        )
        self.assertEqual(
            self.client.get("/front/clock", headers=self.admin).status_code, 409
        )
        self.factory.assert_not_called()
        response = self.client.get("/back/clock", headers=self.admin)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            response.json(),
            {"utc": "2026-11-01T06:02:15Z", "mode": "manual", "ntp_server": None},
        )
        self.factory.assert_called_once_with(
            "relay.example",
            8081,
            "test",
            "fixture",
            encrypt=False,
            adjust_time=True,
            nat_override=True,
        )
        self.assertEqual(
            self.camera.method_calls[:2],
            [call.update_xaddrs(), call.create_devicemgmt_service()],
        )
        self.device.SetSystemDateAndTime.assert_not_awaited()
        self.device.SetNTP.assert_not_awaited()
        self.camera.close.assert_awaited_once()

    def test_reported_time_optional_and_dhcp_server_used(self):
        clock = _clock("NTP")
        clock.UTCDateTime = None
        self.device.GetSystemDateAndTime.return_value = clock
        self.device.GetNTP.return_value = NS(
            FromDHCP=True,
            NTPFromDHCP=[NS(Type="DNS", DNSname="time.test")],
            NTPManual=[NS(Type="DNS", DNSname="inactive.test")],
        )
        self.assertEqual(
            self.client.get("/back/clock", headers=self.admin).json(),
            {"utc": None, "mode": "ntp", "ntp_server": "time.test"},
        )

    def test_invalid_updates_never_connect(self):
        for payload in (
            {"mode": "ntp", "ntp_server": server}
            for server in (
                "",
                "http://pool.test",
                "127.0.0.1:123",
                "bad@host",
                "-ntp.test",
                "a..b",
                "fe80::1%eth0",
                "a" * 64,
                "300.2.3.4",
            )
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.put(payload).status_code, 422)
        for payload in (
            {"mode": "manual", "utc": "2026-01-01T12:00:00"},
            {"mode": "manual", "utc": "1735689600"},
            {"mode": "manual", "utc": 1735689600},
            {"mode": "manual", "utc": "2026-02-30T12:00:00Z"},
            {"mode": "manual", "utc": "0001-01-01T00:00:00+01:00"},
            {"mode": "manual", "ntp_server": "time.test"},
            {"mode": "ntp", "ntp_server": "time.test", "utc": "2026-01-01T00:00:00Z"},
            {"mode": "ntp", "ntp_server": "time.test", "host": "other.test"},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.put(payload).status_code, 422)
        self.factory.assert_not_called()

    def test_non_amcrest_fails_before_clock_calls(self):
        self.device.GetDeviceInformation.return_value = NS(Manufacturer="Other")
        self.assertEqual(
            self.put({"mode": "ntp", "ntp_server": "time.test"}).status_code, 409
        )
        self.device.GetSystemDateAndTime.assert_not_awaited()
        self.device.SetNTP.assert_not_awaited()
        self.camera.close.assert_awaited_once()

    def test_manual_write_converts_offset_preserves_dst_and_reads_back(self):
        before = _clock("NTP")
        self.device.GetSystemDateAndTime.side_effect = [before, _clock("Manual")]
        response = self.put({"mode": "manual", "utc": "2026-11-01T01:02:13-05:00"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["utc"], "2026-11-01T06:02:15Z")
        self.device.SetSystemDateAndTime.assert_awaited_once_with(
            {
                "DateTimeType": "Manual",
                "TimeZone": before.TimeZone,
                "DaylightSavings": True,
                "UTCDateTime": {
                    "Date": {"Year": 2026, "Month": 11, "Day": 1},
                    "Time": {"Hour": 6, "Minute": 2, "Second": 13},
                },
            }
        )
        self.device.SetNTP.assert_not_awaited()
        self.assertEqual(self.camera.update_xaddrs.await_count, 2)

    def test_manual_readback_allows_elapsed_time(self):
        with patch("frigate.util.camera_clock.monotonic", side_effect=[100.0, 105.0]):
            response = self.put({"mode": "manual", "utc": "2026-11-01T06:02:10Z"})
        self.assertEqual(response.status_code, 200, response.text)

    def test_manual_ignored_write_and_unusable_utc_are_not_success(self):
        for returned_utc in (_clock().UTCDateTime, None, NS(Date=None, Time=None)):
            with self.subTest(utc=returned_utc):
                after = _clock()
                after.UTCDateTime = returned_utc
                self.device.GetSystemDateAndTime.side_effect = [_clock(), after]
                response = self.put({"mode": "manual", "utc": "2026-11-01T05:00:00Z"})
                self.assertEqual(response.status_code, 502)
                self.assertIn("may have changed", response.text)

    def test_ntp_write_orders_calls_and_uses_correct_host_types(self):
        self.config.ignore_time_mismatch = False
        before = _clock()
        before.DaylightSavings = False
        for value, kind, key in [
            ("pool.example", "DNS", "DNSname"),
            ("192.0.2.10", "IPv4", "IPv4Address"),
            ("2001:db8::10", "IPv6", "IPv6Address"),
        ]:
            with self.subTest(value=value):
                self.device.reset_mock()
                self.device.GetSystemDateAndTime.side_effect = [before, _clock("NTP")]
                host = {"Type": kind, key: value}
                self.device.GetNTP.return_value = NS(
                    FromDHCP=False, NTPManual=[NS(**host)]
                )
                response = self.put({"mode": "ntp", "ntp_server": value})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["ntp_server"], value)
                self.assertEqual(
                    self.device.method_calls,
                    [
                        call.GetDeviceInformation(),
                        call.GetSystemDateAndTime(),
                        call.SetNTP({"FromDHCP": False, "NTPManual": [host]}),
                        call.SetSystemDateAndTime(
                            {
                                "DateTimeType": "NTP",
                                "TimeZone": before.TimeZone,
                                "DaylightSavings": False,
                            }
                        ),
                        call.GetSystemDateAndTime(),
                        call.GetNTP(),
                    ],
                )

    def test_partial_write_reports_uncertainty_without_raw_fault_or_retry(self):
        self.device.SetSystemDateAndTime.side_effect = Fault("fixture-sensitive")
        response = self.put({"mode": "ntp", "ntp_server": "pool.test"})
        self.assertEqual(response.status_code, 502)
        self.assertIn("may have changed", response.text)
        self.assertNotIn("fixture-sensitive", response.text)
        self.device.SetNTP.assert_awaited_once()
        self.device.SetSystemDateAndTime.assert_awaited_once()
        self.camera.close.assert_awaited_once()

    def test_unchanged_mode_is_not_reported_as_success(self):
        response = self.put({"mode": "ntp", "ntp_server": "pool.test"})
        self.assertEqual(response.status_code, 502)
        self.assertIn("may have changed", response.text)

    def test_timeout_closes_session_without_writing(self):
        async def hang():
            await asyncio.Future()

        self.camera.update_xaddrs.side_effect = hang
        with patch("frigate.util.camera_clock.CLOCK_TIMEOUT", 0.01):
            response = self.client.get("/back/clock", headers=self.admin)
        self.assertEqual(response.status_code, 504)
        self.device.SetNTP.assert_not_awaited()
        self.camera.close.assert_awaited_once()
