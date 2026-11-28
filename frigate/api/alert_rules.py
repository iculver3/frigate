"""Manage and validate administrator-defined alert rules."""

from fastapi import APIRouter, Depends, HTTPException, Request

from frigate.alert_rules.store import ENVIRONMENT_LABELS, Rule
from frigate.api.auth import require_role
from frigate.api.defs.tags import Tags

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
