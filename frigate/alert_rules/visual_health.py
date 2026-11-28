"""Low-frequency visual observations for camera health rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from frigate.const import ALERT_FRAME_MAX_AGE

if TYPE_CHECKING:
    from frigate.camera.state import CameraState


_WIDTH, _HEIGHT = 160, 96
_PATCH = 16
# One 16x16 background landmark centered in each of twelve cells.
_LANDMARKS = tuple((x, y) for y in (8, 40, 72) for x in (12, 52, 92, 132))


@dataclass(frozen=True, eq=False)
class VisualSample:
    """Private, reduced luma image from one timestamped capture."""

    frame_time: float
    source_shape: tuple[int, int]
    gray: np.ndarray
    fixed_view: bool


@dataclass(frozen=True)
class VisualObservation:
    """Instantaneous predicates. Persistence and notification belong to the engine."""

    stream_frozen: bool = False
    camera_obstructed: bool = False
    camera_moved: bool = False


def sample_visual_health(state: CameraState, stamp: float) -> VisualSample | None:
    """Sample an enabled camera's latest fresh I420 luma plane at wall time stamp."""
    if not state.camera_config.enabled:
        return None
    with state.current_frame_lock:
        # CameraState atomically replaces its copied array; it never mutates it.
        source, frame_time = state._current_frame, state.current_frame_time
    if (
        not (frame_time > 0 and 0 <= stamp - frame_time < ALERT_FRAME_MAX_AGE)
        or source.ndim != 2
        or source.dtype != np.uint8
    ):
        return None
    rows, width = source.shape
    height = rows * 2 // 3
    if rows % 3 or width % 2 or height < _PATCH or width < _PATCH:
        return None
    luma: np.ndarray = source[:height]
    # Area-resizing a 4K frame directly sums every source pixel. First sample
    # a bounded grid, then average its neighborhoods to suppress sampling noise.
    if height > 2 * _HEIGHT or width > 2 * _WIDTH:
        luma = cv2.resize(
            luma, (2 * _WIDTH, 2 * _HEIGHT), interpolation=cv2.INTER_LINEAR
        )
    gray = cv2.resize(luma, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
    # Even completed manual ONVIF moves and presets need not leave motion
    # timestamps. Never compare these cameras against a purported fixed view.
    onvif = state.camera_config.onvif
    fixed_view = not (onvif.host or onvif.autotracking.enabled)
    return VisualSample(frame_time, (height, width), gray, fixed_view)


def _effectively_same(left: np.ndarray, right: np.ndarray) -> bool:
    diff = cv2.absdiff(left, right)
    return cv2.mean(diff)[0] <= 0.25 and int(np.count_nonzero(diff > 3)) <= 12


def _detail(patch: np.ndarray) -> float:
    """Mean neighboring luma variation, independent of a brightness offset."""
    return (
        cv2.norm(patch[:, 1:], patch[:, :-1], cv2.NORM_L1)
        + cv2.norm(patch[1:], patch[:-1], cv2.NORM_L1)
    ) / (2 * _PATCH * (_PATCH - 1))


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    return float(cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0])


def _distributed(points: list[tuple[int, int]]) -> bool:
    # A majority distributed into all four outer corners cannot be supplied
    # by one small moving foreground object in an otherwise featureless view.
    corners = {(x < _WIDTH // 2, y == 8) for x, y in points if y != 40}
    return len(points) >= 8 and len(corners) == 4


@dataclass
class _Reference:
    gray: np.ndarray
    landmarks: list[tuple[int, int, float]]

    @classmethod
    def establish(cls, previous: np.ndarray, gray: np.ndarray) -> _Reference | None:
        stable = []
        for x, y in _LANDMARKS:
            patch = gray[y : y + _PATCH, x : x + _PATCH]
            detail = _detail(patch)
            if (
                detail >= 3
                and _correlation(previous[y : y + _PATCH, x : x + _PATCH], patch)
                >= 0.85
            ):
                stable.append((x, y, detail))
        return (
            cls(gray, stable) if _distributed([(x, y) for x, y, _ in stable]) else None
        )

    def compare(self, gray: np.ndarray) -> tuple[bool, bool]:
        """Check independent landmarks for loss of detail or consensus displacement."""
        lost: list[tuple[int, int]] = []
        shifts: list[tuple[int, int, int, int]] = []
        for x, y, detail in self.landmarks:
            reference = self.gray[y : y + _PATCH, x : x + _PATCH]
            patch = gray[y : y + _PATCH, x : x + _PATCH]
            # High correlation at the original location also rules out gain
            # changes that preserve scene structure but reduce contrast.
            if _correlation(patch, reference) >= 0.82:
                continue
            if _detail(patch) < detail * 0.30:
                lost.append((x, y))
            left, top = max(0, x - 20), max(0, y - 16)
            search = gray[top : y + _PATCH + 16, left : x + _PATCH + 20]
            scores = cv2.matchTemplate(search, reference, cv2.TM_CCOEFF_NORMED)
            _, confidence, _, (i, j) = cv2.minMaxLoc(scores)
            dx, dy = i + left - x, j + top - y
            if confidence < 0.80 or max(abs(dx), abs(dy)) < 3:
                continue
            # Repeating textures can produce equally good peaks in a static scene.
            scores[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3] = -1
            if confidence - cv2.minMaxLoc(scores)[1] >= 0.08:
                shifts.append((x, y, dx, dy))
        for _, _, dx, dy in shifts:
            agreeing = [
                (x, y)
                for x, y, sx, sy in shifts
                if abs(dx - sx) <= 2 and abs(dy - sy) <= 2
            ]
            if _distributed(agreeing):
                return False, True
        return _distributed(lost), False


class VisualHealthTracker:
    """One camera's reference and freeze anchor, retained only while rules are active."""

    def __init__(self) -> None:
        self._previous: VisualSample | None = None
        self._observed_at = 0.0
        self._reference: _Reference | None = None
        self._freeze_anchor: np.ndarray | None = None

    def update(
        self, sample: VisualSample | None, monotonic_now: float
    ) -> VisualObservation:
        """Compare a distinct fresh frame, resetting continuity across observation gaps."""
        previous = self._previous
        gap = monotonic_now - self._observed_at
        self._previous, self._observed_at = sample, monotonic_now
        if (
            sample is None
            or previous is None
            or not 0 < sample.frame_time - previous.frame_time < ALERT_FRAME_MAX_AGE
            or not 0 < gap < ALERT_FRAME_MAX_AGE
            or sample.source_shape != previous.source_shape
        ):
            self._reference = None
            self._freeze_anchor = None if sample is None else sample.gray
            return VisualObservation()
        gray = sample.gray
        frozen = self._freeze_anchor is not None and _effectively_same(
            self._freeze_anchor, gray
        )
        if not frozen:
            self._freeze_anchor = gray
        obstructed = moved = False
        if not sample.fixed_view or not previous.fixed_view:
            self._reference = None
        elif self._reference is None:
            self._reference = _Reference.establish(previous.gray, gray)
        elif not np.array_equal(gray, self._reference.gray):
            obstructed, moved = self._reference.compare(gray)
        return VisualObservation(frozen, obstructed, moved)
