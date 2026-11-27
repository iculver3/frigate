"""Types for event management."""

from enum import Enum


class EventTypeEnum(str, Enum):
    api = "api"
    activity = "activity"
    tracked_object = "tracked_object"


class EventStateEnum(str, Enum):
    start = "start"
    update = "update"
    end = "end"


class RegenerateDescriptionEnum(str, Enum):
    thumbnails = "thumbnails"
    snapshot = "snapshot"
