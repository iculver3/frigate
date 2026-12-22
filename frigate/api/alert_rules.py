"""Manage and validate administrator-defined alert rules."""

from fastapi import APIRouter, Depends, HTTPException, Request

from frigate.alert_rules.store import (
    AUDIO_RULES,
    ENVIRONMENT_LABELS,
    HEALTH_RULES,
    ZONE_FRAME_RULES,
    Rule,
    supports_audio_rule,
    supports_extended_inactivity,
    supports_health_rule,
    supports_zone_rule,
)
from frigate.api.auth import require_role
from frigate.api.defs.tags import Tags
from frigate.data_processing.common.fall_detection.model import verified_pose_bytes

router = APIRouter(
    prefix="/alert-rules",
    tags=[Tags.notifications],
    dependencies=[Depends(require_role(["admin"]))],
)


def _engine(request: Request):
    engine = getattr(request.app.dispatcher, "alert_rules", None)
    if engine is None:
        raise HTTPException(503, "Alert rules unavailable")
    return engine


def _validate(rule: Rule, request: Request):
    cameras = request.app.frigate_config.cameras
    if rule.camera != "all" and rule.camera not in cameras:
        raise HTTPException(422, "Unknown camera")
    targets = list(cameras.values()) if rule.camera == "all" else [cameras[rule.camera]]
    if rule.enabled and rule.rule_type in HEALTH_RULES:
        if not any(supports_health_rule(c, rule) for c in targets):
            raise HTTPException(422, "health_camera_unavailable")
        return
    if rule.enabled and rule.rule_type in ZONE_FRAME_RULES:
        if not any(supports_zone_rule(c, rule) for c in targets):
            raise HTTPException(422, "zone_detection_unavailable")
        return
    if rule.enabled and rule.rule_type in AUDIO_RULES:
        if not any(supports_audio_rule(c, rule.rule_type) for c in targets):
            raise HTTPException(422, "audio_detection_unavailable")
        return
    if rule.enabled and rule.rule_type == "extended_inactivity":
        if not any(supports_extended_inactivity(c) for c in targets):
            raise HTTPException(422, "extended_inactivity_unavailable")
        return
    if rule.enabled and rule.rule_type == "possible_fall":
        config = request.app.frigate_config.fall_detection
        if not config.experimental_live_fall or not any(
            c.enabled
            and c.detect.enabled
            and "person" in c.objects.track
            and c.fall_detection.enabled
            and not c.fall_detection.shadow_mode
            and not c.fall_detection.viewpoint_limit(
                c.onvif.host, c.onvif.autotracking.enabled
            )
            and (
                not c.fall_detection.required_zones
                or any(
                    z.enabled and (not z.objects or "person" in z.objects)
                    for name, z in c.zones.items()
                    if name in c.fall_detection.required_zones
                )
            )
            for c in targets
        ):
            raise HTTPException(422, "live_fall_unavailable")
        if not config.pose_model_path:
            raise HTTPException(422, "fall_pose_model_unavailable")
        try:
            verified_pose_bytes(config.pose_model_path)
        except (ValueError, OSError):
            raise HTTPException(422, "fall_pose_model_unavailable") from None
        return
    if rule.enabled and (hazard_labels := ENVIRONMENT_LABELS.get(rule.rule_type)):
        for camera in targets:
            if not camera.enabled or not camera.detect.enabled:
                continue
            tracked = set(camera.objects.track)
            if rule.zone != "entire_frame":
                zone = camera.zones.get(rule.zone)
                if zone is None or not zone.enabled:
                    continue
                if zone.objects:
                    tracked.intersection_update(zone.objects)
            if any(label.casefold() in hazard_labels for label in tracked):
                return
        raise HTTPException(422, "environmental_detection_unavailable")
    if not any(
        (rule.zone == "entire_frame" or rule.zone in c.zones)
        and (rule.object_type == "any" or rule.object_type in c.objects.track)
        for c in targets
    ):
        raise HTTPException(
            422, "No selected camera has that zone and object classification"
        )


@router.get("")
def list_alert_rules(request: Request):
    """List saved rules and recent matches."""
    return _engine(request).store.listing()


@router.post("/validate")
def validate_alert_rule(rule: Rule, request: Request):
    """Validate the configuration without saving it or sending a notification."""
    _validate(rule, request)
    return rule


@router.post("", status_code=201)
def create_alert_rule(rule: Rule, request: Request):
    """Create a rule for the evaluator."""
    _validate(rule, request)
    return {"id": _engine(request).store.save(rule)}


@router.put("/{rule_id}")
def update_alert_rule(rule_id: str, rule: Rule, request: Request):
    """Edit or pause a rule and reset its condition timers."""
    _validate(rule, request)
    try:
        return {"id": _engine(request).store.save(rule, rule_id)}
    except KeyError:
        raise HTTPException(404, "Rule not found") from None


@router.delete("/{rule_id}")
def delete_alert_rule(rule_id: str, request: Request):
    """Remove a rule without removing its match history."""
    try:
        _engine(request).store.delete(rule_id)
    except KeyError:
        raise HTTPException(404, "Rule not found") from None
    return {"success": True}
