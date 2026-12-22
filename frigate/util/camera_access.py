"""Effective camera access for trusted account identities."""

from frigate.config import FrigateConfig
from frigate.models import User

# Local usernames cannot contain spaces. This proxy fallback cannot match a grant.
UNIDENTIFIED_VIEWER = "unidentified viewer"


def restricted(config: FrigateConfig, role: str) -> bool:
    """Return whether camera-scoped checks are required for this role."""
    return role != "admin" and (
        role == "viewer"
        or role not in config.auth.roles
        or bool(config.auth.roles[role])
    )


def allowed_groups(
    config: FrigateConfig, role: str, username: str | None = None
) -> list[str]:
    """Return configured group names explicitly visible to the account."""
    if role == "admin" or (role != "viewer" and role in config.auth.roles):
        return list(config.camera_groups)
    if (
        role != "viewer"
        or not username
        or username in ("anonymous", UNIDENTIFIED_VIEWER)
    ):
        return []

    grants = (
        User.select(User.camera_groups)
        .where((User.username == username) & (User.role == "viewer"))
        .scalar()
    )
    if not isinstance(grants, list):
        return []
    return [name for name in config.camera_groups if name in grants]


def allowed_cameras(
    config: FrigateConfig, role: str, username: str | None = None
) -> list[str]:
    """Resolve live group membership; never reinterpret an empty viewer grant as all."""
    if role == "admin":
        return list(config.cameras)
    if role != "viewer":
        return User.get_allowed_cameras(role, config.auth.roles, set(config.cameras))

    names: set[str] = set()
    for group in allowed_groups(config, role, username):
        cameras = config.camera_groups[group].cameras
        if isinstance(cameras, str):
            cameras = [camera.strip() for camera in cameras.split(",")]
        names.update(cameras)
    return [name for name in config.cameras if name in names]
