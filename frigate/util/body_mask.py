"""Render live person masks without identifying faces or changing source frames."""

import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np

Box = tuple[int, int, int, int]
_detectors = threading.local()


class PersonMask(NamedTuple):
    body: Box
    face: Box | None


def _box(coords: Iterable[int]) -> Box:
    x1, y1, x2, y2 = map(int, coords)
    return x1, y1, x2, y2


def snapshot_person_masks(
    detections: Iterable[dict[str, Any]],
    frame_time: float,
    detected_boxes: Iterable[Box] = (),
) -> tuple[PersonMask, ...]:
    """Freeze the track boxes published with this frame, not historical face data."""
    people = []
    for obj in detections:
        if obj["label"] != "person":
            continue
        body = _box(obj["box"])
        face = None
        if obj["frame_time"] == frame_time:
            best = max(
                (a for a in obj["attributes"] if a["label"] == "face"),
                key=lambda a: a["score"],
                default=None,
            )
            if best is not None:
                face = _box(best["box"])
        elif obj.get("estimate") is not None:
            # During a missed detection, cover both the old and predicted position.
            x1, y1, x2, y2 = obj["estimate"]
            body = (
                min(body[0], x1),
                min(body[1], y1),
                max(body[2], x2),
                max(body[3], y2),
            )
        people.append(PersonMask(body, face))
    # The tracker requires multiple hits before publishing a new person.
    # Cover the first hits too, without creating events for tentative tracks.
    tracked_boxes = {p.body for p in people}
    people.extend(
        PersonMask(box, None)
        for box in map(_box, detected_boxes)
        if box not in tracked_boxes
    )
    return tuple(people)


def _locate_face(crop: np.ndarray) -> Box | None:
    h, w = crop.shape[:2]
    if min(w, h) < 24:
        return None
    if not hasattr(_detectors, "face"):
        # CascadeClassifier has mutable scratch space. Do not share it across
        # concurrent MJPEG request threads.
        data = getattr(cv2, "data", None)
        path = (
            Path(data.haarcascades) / "haarcascade_frontalface_default.xml"
            if data
            else None
        )
        _detectors.face = (
            cv2.CascadeClassifier(str(path)) if path and path.is_file() else None
        )
    cascade = _detectors.face
    if cascade is None or cascade.empty():
        return None
    scale = min(1.0, 320 / max(w, h))
    small = (
        cv2.resize(
            crop,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1
        else crop
    )
    faces = cascade.detectMultiScale(
        cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scaleFactor=1.1, minNeighbors=6
    )
    if len(faces) != 1:
        return None
    x, y, fw, fh = faces[0]
    return (
        int(x / scale),
        int(y / scale),
        int((x + fw) / scale) - 1,
        int((y + fh) / scale) - 1,
    )


def mask_person_bodies(frame: np.ndarray, people: tuple[PersonMask, ...]) -> None:
    """Black out each person's box except their detected face on a private BGR frame."""
    height, width = frame.shape[:2]
    for (left, top, right, bottom), face in people:
        x, y = max(0, left), max(0, top)
        r, b = min(width, right + 1), min(height, bottom + 1)
        if x >= r or y >= b:
            continue
        crop = frame[y:b, x:r]
        if face is None:
            local = _locate_face(crop)
            if local is not None:
                face = x + local[0], y + local[1], x + local[2], y + local[3]
        if face is None or not (
            x <= face[0] <= face[2] < r and y <= face[1] <= face[3] < b
        ):
            crop[:] = 0
            continue
        # Only blacken pixels; never restore pixels hidden by an overlapping body.
        fx, fy, fr, fb = face
        frame[y:fy, x:r] = 0
        frame[fb + 1 : b, x:r] = 0
        frame[fy : fb + 1, x:fx] = 0
        frame[fy : fb + 1, fr + 1 : r] = 0
