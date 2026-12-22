"""Authorization helpers for JSMPEG websocket clients."""

import multiprocessing as mp
from multiprocessing.managers import SyncManager
from typing import Any

from peewee import DatabaseError

from frigate.config import FrigateConfig
from frigate.models import User
from frigate.util.camera_access import allowed_cameras, restricted


class SharedCameraGroups:
    """Authoritative API topology, shared with current and replacement output workers."""

    def __init__(self, config: FrigateConfig, manager: SyncManager) -> None:
        self._store = manager.Namespace()
        self._revision = mp.Value("Q", 0)
        self._local_revision = -1
        self.install(config)

    def install(self, config: FrigateConfig) -> None:
        """Invalidate the old snapshot even if publishing the replacement fails."""
        with self._revision.get_lock():
            self._revision.value += 1
            # Ignore camera names that are no longer configured even if the
            # output worker missed the independent camera-removal broadcast.
            groups = {}
            for name, group in config.camera_groups.items():
                cameras = group.cameras
                if isinstance(cameras, str):
                    cameras = [camera.strip() for camera in cameras.split(",")]
                groups[name] = group.model_copy(
                    update={
                        "cameras": [cam for cam in cameras if cam in config.cameras]
                    }
                )
            self._store.snapshot = (self._revision.value, groups)

    def refresh(self, config: FrigateConfig) -> bool:
        """Refresh the process-local copy at most once per runtime config swap."""
        with self._revision.get_lock():
            current = self._revision.value
            if current != self._local_revision:
                try:
                    revision, groups = self._store.snapshot
                except (EOFError, OSError):
                    return False
                if revision != current:
                    return False
                config.camera_groups = groups
                self._local_revision = current
        return True


def ws_role_is_current(ws: Any) -> bool:
    """Require a new authenticated connection after a native account changes role."""
    environ = ws.environ or {}
    if environ.get("HTTP_REMOTE_AUTH_NATIVE") != "1":
        return True
    username = environ.get("HTTP_REMOTE_USER")
    role = environ.get("HTTP_REMOTE_ROLE")
    try:
        return bool(
            username
            and role
            and User.select(User.username)
            .where((User.username == username) & (User.role == role))
            .exists()
        )
    except DatabaseError:
        return False


def ws_needs_delivery_check(ws: Any, config: FrigateConfig) -> bool:
    """Viewer assignments and native session roles can change after a handshake."""
    environ = ws.environ or {}
    return environ.get("HTTP_REMOTE_AUTH_NATIVE") == "1" or "viewer" in ws_valid_roles(
        ws, config
    )


def ws_valid_roles(ws: Any, config: FrigateConfig) -> list[str]:
    """Get recognized roles from the authentication subrequest."""
    role_header = (ws.environ or {}).get("HTTP_REMOTE_ROLE", "")
    roles = [
        role.strip()
        for role in role_header.split(config.proxy.separator)
        if role.strip()
    ]
    return [role for role in roles if role in config.auth.roles]


def ws_is_unrestricted(ws: Any, config: FrigateConfig) -> bool:
    """Return whether any recognized role grants access to composite feeds."""
    return any(not restricted(config, role) for role in ws_valid_roles(ws, config))


def ws_allowed_cameras(ws: Any, config: FrigateConfig) -> set[str]:
    """Resolve current camera grants without caching the handshake's permissions."""
    username = (ws.environ or {}).get("HTTP_REMOTE_USER")
    refresh = getattr(ws, "refresh_viewer_groups", None)
    return {
        camera
        for role in ws_valid_roles(ws, config)
        if role != "viewer" or refresh is None or refresh(config)
        for camera in allowed_cameras(config, role, username)
    }


def ws_has_camera_access(ws: Any, camera_name: str, config: FrigateConfig) -> bool:
    """Return True when a websocket client is authorized for the camera path."""
    if not ws_role_is_current(ws):
        return False
    if ws_is_unrestricted(ws, config):
        return True
    try:
        return camera_name != "birdseye" and camera_name in ws_allowed_cameras(
            ws, config
        )
    except DatabaseError:
        return False


def send_camera_chunk(
    ws: Any, camera: str, config: FrigateConfig, chunk: bytes
) -> None:
    """Authorize queued video at delivery so grants cannot outlive the assignment."""
    if ws_needs_delivery_check(ws, config):
        ws.send(
            lambda: chunk if ws_has_camera_access(ws, camera, config) else None,
            binary=True,
        )
    elif ws_has_camera_access(ws, camera, config):
        ws.send(chunk, binary=True)
