"""Connect isolated upload workers to Frigate's configured NVIDIA detector."""

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from frigate.config import FrigateConfig
from frigate.data_processing.common.fall_detection.contracts import Assessment
from frigate.jobs.activity_clip import (
    ClipAnalyzer,
    ClipError,
    ClipProviders,
    FrigateFileTracker,
)

logger = logging.getLogger(__name__)


def create_clip_analyzer(
    config: Callable[[], FrigateConfig], live_busy: Callable[[], bool]
) -> ClipAnalyzer:
    """Resolve current models on job start, without holding up app startup."""

    @contextmanager
    def slot() -> Iterator[bool]:
        # Never take a live worker lock. A newly arrived live request waits at
        # most for the GPU work already submitted, not the rest of the clip.
        yield not live_busy()

    def providers() -> ClipProviders:
        import onnxruntime as ort

        from frigate.data_processing.common.fall_detection.engine import (
            PoseActivityEngine,
        )
        from frigate.data_processing.common.fall_detection.model import (
            load_pose_estimator,
        )
        from frigate.data_processing.common.fall_detection.slip import SlipClassifier
        from frigate.data_processing.common.fall_detection.temporal import (
            MODEL_VERSION,
            UploadShadowFallClassifier,
        )
        from frigate.detectors.detection_runners import snapshot_loaded_devices
        from frigate.detectors.device import build_detector_config

        current = config()
        model = current.primary_model
        device = next(
            (
                spec
                for spec in current.devices_for_model(model)
                if spec.detector == "onnx" and spec.device != "CPU"
            ),
            None,
        )
        if (
            device is None
            or model.path is None
            or "CUDAExecutionProvider" not in ort.get_available_providers()
        ):
            raise ClipError("detector_unavailable", 503)
        try:
            tracker = FrigateFileTracker.from_local_model(
                build_detector_config(device, model), min_score=0.5
            )
        except Exception as exc:
            logger.warning("Unable to load GPU clip detector: %s", type(exc).__name__)
            raise ClipError("detector_unavailable", 503) from None
        if snapshot_loaded_devices().get(model.path, ("", ""))[1] not in (
            "CUDA",
            "TensorRT",
        ):
            raise ClipError("detector_unavailable", 503)

        settings = current.fall_detection
        pose = None
        if settings.pose_model_path:
            try:
                estimator = load_pose_estimator(
                    settings.pose_model_path,
                    device.device or "AUTO",
                    min_confidence=settings.min_confidence,
                )
                if estimator.runner.device_name in ("CUDA", "TensorRT"):
                    pose = estimator
            except Exception as exc:
                logger.warning(
                    "Unable to load GPU clip pose model: %s", type(exc).__name__
                )
        if os.environ.get("FRIGATE_EXPERIMENTAL_UPLOAD_V3") == "1":
            from frigate.jobs.activity_upload_v3 import load_upload_classifiers

            if pose is None:
                raise ClipError("classifier_unavailable", 503)
            try:
                fall_v3, slip_v3 = load_upload_classifiers(device.device or "AUTO")
            except Exception as exc:
                logger.warning(
                    "Unable to load v3 upload classifiers: %s", type(exc).__name__
                )
                raise ClipError("classifier_unavailable", 503) from None
            return ClipProviders(
                tracker=tracker,
                engine=PoseActivityEngine(
                    pose,
                    fall_classifier=fall_v3,
                    slip_classifier=slip_v3,
                    max_gap_s=settings.max_gap_s,
                    history_s=settings.history_s,
                    cooldown_s=settings.cooldown_s,
                ),
                slot=slot,
                initial=(fall_v3.score(()), slip_v3.score(())),
            )
        slip = SlipClassifier.load(
            settings.slip_manifest_path, device=device.device or "AUTO"
        )
        return ClipProviders(
            tracker=tracker,
            engine=PoseActivityEngine(
                pose,
                fall_classifier=UploadShadowFallClassifier(),
                slip_classifier=slip,
                max_gap_s=settings.max_gap_s,
                history_s=settings.history_s,
                cooldown_s=settings.cooldown_s,
            ),
            slot=slot,
            initial=(
                Assessment(
                    action="possible_fall",
                    verdict="insufficient_evidence" if pose else "unavailable",
                    model_version=MODEL_VERSION if pose else None,
                ),
                slip.score(())
                if pose
                else Assessment(
                    action="possible_slip", verdict="unavailable", model_version=None
                ),
            ),
        )

    return ClipAnalyzer(providers, startup_slot=slot)
