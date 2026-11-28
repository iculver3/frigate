"""Configuration for opt-in person activity analysis."""

from typing import Literal, Self

from pydantic import Field, model_validator

from .base import FrigateBaseModel


class ActivitySamplingConfig(FrigateBaseModel):
    enabled: bool = Field(
        default=False,
        title="Enable activity analysis",
        description="Analyze confirmed person tracks on fixed cameras for possible falls and slips.",
    )
    shadow_mode: bool = Field(
        default=True,
        title="Shadow mode",
        description="Log incident transitions locally without storing or broadcasting them.",
    )
    sample_fps: float = Field(
        default=5,
        gt=0,
        le=30,
        title="Maximum samples per second",
        description="Upper bound per person, without changing the camera detect frame rate.",
    )
    min_area: int = Field(
        default=1024,
        ge=1,
        le=16777216,
        title="Minimum person area",
        description="Skip person boxes smaller than this area in detect-stream pixels.",
    )
    required_zones: list[str] = Field(
        default_factory=list,
        title="Required zones",
        description="Analyze a person only while in at least one of these zones. Empty means all zones.",
    )
    max_lag_s: float = Field(
        default=1,
        gt=0,
        le=5,
        title="Maximum live frame lag",
        description="Discard samples older than this many seconds, including inference time.",
    )


class CameraFallDetectionConfig(ActivitySamplingConfig):
    onvif_fixed_view: bool = Field(
        default=False,
        title="Confirm a fixed ONVIF viewpoint",
        description="Enable analysis on this ONVIF-configured camera only if it is physically fixed and does not pan, tilt or zoom. Autotracking remains unsupported.",
    )

    def viewpoint_limit(self, onvif_host: str, autotracking: bool) -> str | None:
        """Identify camera policies where local body motion cannot be isolated."""
        if autotracking:
            return "unsupported_autotracking"
        if onvif_host and not self.onvif_fixed_view:
            return "onvif_viewpoint_unverified"
        return None


class FallDetectionConfig(ActivitySamplingConfig):
    experimental_live_fall: bool = Field(
        default=False,
        title="Experimental live fall classifier",
        description="Evaluate observed standing, rapid descent and sustained down posture on live person tracks. Accuracy is not validated. Only cameras with activity enabled and shadow mode off can publish possible falls.",
    )
    pose_model_path: str | None = Field(
        default=None,
        title="Local pose model",
        description="Path to the checksum-verified local pose model. No model is downloaded.",
    )
    slip_manifest_path: str | None = Field(
        default=None,
        title="Local slip classifier manifest",
        description="Path to the approved local slip model manifest. Without one, slip classification is unavailable.",
    )
    device: Literal["AUTO", "CPU", "GPU"] = Field(
        default="AUTO",
        title="Inference device",
        description="Device requested for the local activity models.",
    )
    min_confidence: float = Field(
        default=0.3,
        ge=0,
        le=1,
        title="Minimum joint confidence",
        description="Ignore pose joints below this confidence threshold.",
    )
    max_gap_s: float = Field(
        default=0.75,
        gt=0,
        le=5,
        title="Maximum observation gap",
        description="Reset evidence after this many seconds between usable observations.",
    )
    history_s: float = Field(
        default=4,
        gt=0,
        le=30,
        title="History duration",
        description="Maximum duration of the pose history used by the activity engine.",
    )
    cooldown_s: float = Field(
        default=3,
        ge=0,
        le=300,
        title="Incident cooldown",
        description="Minimum cooldown in seconds between incidents for the same action.",
    )

    @model_validator(mode="after")
    def check_history(self) -> Self:
        """Keep the observation gap within the configured history."""
        if self.max_gap_s > self.history_s:
            raise ValueError("max_gap_s cannot exceed history_s")
        return self
