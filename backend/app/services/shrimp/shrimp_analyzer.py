"""Orchestrates the research pipeline from upload to structured results."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .artifact_store import ShrimpArtifactStore
from .config import ShrimpConfig
from .errors import ShrimpModelUnavailableError
from .image_processing import (
    annotate_instances,
    blur_variance,
    decode_image,
    encode_png,
    render_water_mask,
)
from .measurement_service import Ellipse, Measurement, calibration_scale, estimate_length
from .sam3_service import Sam3WaterService
from .schemas import (
    BoundingBox,
    ComponentStatus,
    ShrimpAnalysisResponse,
    ShrimpDetection,
    ShrimpImages,
    ShrimpModelStatus,
)
from .yolo_service import YoloShrimpService
from .water_gate import choose_gate, review_fallback

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalyzedInstance:
    id: int
    confidence: float
    bounding_box: tuple[float, float, float, float]
    mask: np.ndarray
    origin: tuple[int, int]
    length_px: Optional[float]
    length_mm: Optional[float]
    ellipse: Optional[Ellipse]
    measurement_note: Optional[str]


def _preview(image: np.ndarray) -> bytes:
    factor = min(1.0, 2048 / max(image.shape[:2]))
    if factor < 1:
        image = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return encode_png(image)


def needs_lighting_adjustment(rgb: np.ndarray) -> bool:
    """Restrict the phone pilot to warm, underlit, high-resolution white bowls."""
    h, w = rgb.shape[:2]
    if min(h, w) < 1280:
        return False
    sample = rgb[h // 4:3 * h // 4:16, w // 4:3 * w // 4:16]
    red, green, blue = np.percentile(sample, 75, axis=(0, 1))
    return bool(65 <= green < 190 and 10 <= red - blue <= 50 and red >= green >= blue)


class ShrimpAnalyzer:
    """Run one shrimp detector with a configurable, explicitly reported gate."""

    def __init__(
        self,
        config: ShrimpConfig,
        artifacts: ShrimpArtifactStore,
        sam_service: Optional[Sam3WaterService] = None,
        yolo_service: Optional[YoloShrimpService] = None,
    ) -> None:
        self.config = config
        self.artifacts = artifacts
        self.sam = sam_service or Sam3WaterService(config)
        self.yolo = yolo_service or YoloShrimpService(config)

    def status(self) -> ShrimpModelStatus:
        sam_status = ComponentStatus.model_validate(self.sam.status())
        yolo_status = ComponentStatus.model_validate(self.yolo.status())
        requires_sam = self.config.gate_mode in {"hard", "soft"}
        ready = yolo_status.ready and (sam_status.ready or not requires_sam)
        message = None
        if not yolo_status.ready:
            message = yolo_status.error or "Install the trained shrimp segmentation checkpoint."
        elif requires_sam and not sam_status.ready:
            message = "This gate requires SAM 3. Configure access or use adaptive mode."
        elif self.config.gate_mode == "full" or not sam_status.ready:
            message = "Local YOLO11 will count the full photo. Check the bowl rim for false detections."
        return ShrimpModelStatus(
            ready=ready,
            gate_mode=self.config.gate_mode,
            confidence_threshold=self.config.yolo_confidence_threshold,
            sam3=sam_status,
            yolo11=yolo_status,
            prompt=self.config.sam_prompt,
            image_size=self.config.yolo_image_size,
            message=message,
        )

    def analyze(
        self,
        image_bytes: bytes,
        *,
        reference_length_mm: Optional[float] = None,
        reference_length_px: Optional[float] = None,
    ) -> ShrimpAnalysisResponse:
        started = time.perf_counter()
        decoded = decode_image(image_bytes)
        rgb = decoded.rgb
        logger.info("Shrimp analysis: decoded %dx%d RGB image", decoded.width, decoded.height)
        warnings: list[str] = []

        sharpness = blur_variance(rgb)
        if sharpness < self.config.blur_variance_threshold:
            warnings.append(
                "The image may be blurry. Retake it with the phone steady and "
                "the shrimp in focus if masks appear incomplete."
            )

        scale = calibration_scale(reference_length_mm, reference_length_px)

        yolo_status = self.yolo.status()
        if not bool(yolo_status.get("ready")):
            raise ShrimpModelUnavailableError(
                str(yolo_status.get("error") or self.status().message)
            )

        gate = choose_gate(rgb, self.sam, self.config)
        if (self.config.normalize_phone_photos and gate.report.route == "fallback"
                and needs_lighting_adjustment(rgb)):
            gate.report.lighting_adjusted = True
            warnings.append("Lighting adjusted for a dim, warm photo. Inspect small marks and glare.")
            raw_instances = self.yolo.predict(gate.image, normalize_lighting=True)
        else:
            raw_instances = self.yolo.predict(gate.image)
        raw_instances = review_fallback(gate, raw_instances)
        abstained = gate.report.route == "abstain"
        if gate.report.route in {"abstain", "fallback"}:
            warnings.append(gate.report.reason)
        if gate.report.raw_candidates >= self.config.yolo_max_detections:
            warnings.append("The detection limit was reached. Split the sample into smaller bowls.")
        analyzed: list[AnalyzedInstance] = []
        for instance_id, instance in enumerate(raw_instances, start=1):
            measurement = (
                Measurement(None, None, "Under 20 mask pixels at detector resolution.")
                if instance.detector_area is not None and instance.detector_area < 20
                else estimate_length(instance.mask)
            )
            length_px = measurement.length_px
            length_mm = (
                float(length_px * scale)
                if length_px is not None and scale is not None
                else None
            )
            analyzed.append(
                AnalyzedInstance(
                    id=instance_id,
                    confidence=float(instance.confidence),
                    bounding_box=instance.bounding_box,
                    mask=instance.mask,
                    origin=instance.origin,
                    length_px=length_px,
                    length_mm=length_mm,
                    ellipse=measurement.ellipse,
                    measurement_note=measurement.note,
                )
            )

        if not analyzed:
            warnings.append(
                "No shrimp were detected. Please check the image quality, "
                "ensure the shrimp are visible inside the water, and try again."
            )

        annotated = annotate_instances(rgb, analyzed)
        artifacts_payload: dict[str, bytes] = {
            "original": _preview(rgb),
            "annotated": _preview(annotated),
        }
        if gate.mask is not None:
            artifacts_payload["water_mask"] = _preview(render_water_mask(gate.mask))
            artifacts_payload["water_gated"] = _preview(gate.image)
        if abstained:
            # Keep candidates on the inspection overlay only, never as accepted measurements.
            analyzed = []
        for instance in analyzed:
            artifacts_payload[f"mask_{instance.id:03d}"] = encode_png(
                instance.mask.astype(np.uint8) * 255
            )

        analysis_id, urls = self.artifacts.save(artifacts_payload)
        detections = [
            ShrimpDetection(
                id=instance.id,
                confidence=round(instance.confidence, 4),
                length_px=(
                    round(instance.length_px, 2)
                    if instance.length_px is not None
                    else None
                ),
                length_mm=(
                    round(instance.length_mm, 2)
                    if instance.length_mm is not None
                    else None
                ),
                bounding_box=BoundingBox(
                    x1=round(instance.bounding_box[0], 2),
                    y1=round(instance.bounding_box[1], 2),
                    x2=round(instance.bounding_box[2], 2),
                    y2=round(instance.bounding_box[3], 2),
                ),
                mask_url=urls[f"mask_{instance.id:03d}"],
                measurement_note=instance.measurement_note,
            )
            for instance in analyzed
        ]

        lengths = [
            instance.length_px
            for instance in analyzed
            if instance.length_px is not None
        ]
        confidences = [instance.confidence for instance in analyzed]
        elapsed = time.perf_counter() - started
        logger.info(
            "Shrimp analysis complete: %d masks in %.3fs",
            len(analyzed),
            elapsed,
        )
        return ShrimpAnalysisResponse(
            analysis_id=analysis_id,
            total_shrimp=None if abstained else len(analyzed),
            gate=gate.report,
            image_width=decoded.width,
            image_height=decoded.height,
            confidence_threshold=self.config.yolo_confidence_threshold,
            average_length_px=round(float(np.mean(lengths)), 2) if lengths else None,
            minimum_length_px=round(float(np.min(lengths)), 2) if lengths else None,
            maximum_length_px=round(float(np.max(lengths)), 2) if lengths else None,
            average_confidence=(
                round(float(np.mean(confidences)), 4) if confidences else None
            ),
            processing_time=round(elapsed, 3),
            calibration_available=scale is not None,
            scale_mm_per_px=scale,
            sam_water_scores=gate.scores,
            detections=detections,
            images=ShrimpImages(
                original_url=urls["original"],
                water_mask_url=urls.get("water_mask"),
                water_gated_url=urls.get("water_gated"),
                annotated_url=urls["annotated"],
            ),
            warnings=warnings,
        )
