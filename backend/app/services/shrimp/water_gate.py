"""Adaptive water gating. Agreement and shape thresholds are pilot settings."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .config import ShrimpConfig
from .errors import ShrimpModelUnavailableError, WaterIsolationError
from .image_processing import apply_water_gate
from .sam3_service import Sam3WaterService
from .schemas import GateReport


@dataclass
class GateDecision:
    image: np.ndarray
    mask: np.ndarray | None
    bowl: np.ndarray | None
    scores: list[float]
    report: GateReport


def find_bowl(rgb: np.ndarray) -> np.ndarray | None:
    """Find a large centered rim. Ignore circles without supporting edge pixels."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (7, 7), 1.5)
    sh, sw = gray.shape
    side = min(sh, sw)
    if side < 64:
        return None
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=side * 0.25,
        param1=70, param2=40, minRadius=int(side * 0.28), maxRadius=int(side * 0.60),
    )
    if circles is None:
        return None
    edges = cv2.dilate(cv2.Canny(gray, 35, 70), np.ones((7, 7), np.uint8))
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    for x, y, r in circles[0]:
        if abs(x - sw / 2) > 0.16 * sw or abs(y - sh / 2) > 0.16 * sh:
            continue
        xs = np.rint(x + r * np.cos(angles)).astype(int)
        ys = np.rint(y + r * np.sin(angles)).astype(int)
        valid = (xs >= 0) & (xs < sw) & (ys >= 0) & (ys < sh)
        if valid.mean() < 0.60 or np.mean(edges[ys[valid], xs[valid]] > 0) < 0.55:
            continue
        disk = np.zeros((h, w), np.uint8)
        cv2.circle(disk, (round(x / scale), round(y / scale)), round(r / scale), 1, -1)
        return disk
    return None


def dice_agreement(masks: list[np.ndarray]) -> float:
    # Missing views contribute zero, even when both views failed.
    areas = [np.count_nonzero(m) for m in masks]
    pairs = [
        2 * np.count_nonzero(masks[i] & masks[j]) / max(1, areas[i] + areas[j])
        for i, j in combinations(range(len(masks)), 2)
    ]
    return float(np.mean(pairs)) if pairs else 0.0


def describe_mask(mask: np.ndarray, bowl: np.ndarray | None, report: GateReport) -> None:
    area = cv2.countNonZero(mask)
    report.coverage = area / mask.size
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    report.components = int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= mask.size * 0.01))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = cv2.drawContours(np.zeros_like(mask), contours, -1, 1, cv2.FILLED)
    filled_area = cv2.countNonZero(filled)
    report.hole_fraction = 1 - area / max(1, filled_area)
    largest = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(largest, True)
    report.circularity = 4 * np.pi * cv2.contourArea(largest) / max(1, perimeter**2)
    if bowl is not None:
        report.bowl_iou = cv2.countNonZero(mask & bowl) / max(1, cv2.countNonZero(mask | bowl))


def choose_gate(rgb: np.ndarray, sam: Sam3WaterService, cfg: ShrimpConfig) -> GateDecision:
    mode = cfg.gate_mode
    report = GateReport(mode=mode, route="full", reason="Full image baseline.")
    if mode == "full":
        return GateDecision(rgb, None, None, [], report)

    bowl = find_bowl(rgb) if mode == "adaptive" else None
    report.bowl_found = bowl is not None
    report.route = "fallback"
    report.reason = "Water isolation unavailable. Check the full-image count manually."
    fallback = GateDecision(rgb, None, bowl, [], report)
    if not sam.status()["ready"]:
        if mode == "adaptive":
            return fallback
        raise ShrimpModelUnavailableError("SAM 3 is required for the selected water gate.")

    # Bound SAM post-processing memory on 24 MP phone photos.
    h, w = rgb.shape[:2]
    factor = min(1.0, 1024 / max(h, w))
    view = cv2.resize(rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    try:
        primary = sam.segment_water(view)
    except (WaterIsolationError, ShrimpModelUnavailableError):
        if mode != "adaptive":
            raise
        return fallback

    mask = primary.mask.astype(np.uint8)
    report.confidence = max(primary.scores, default=None)
    fallback.scores = primary.scores
    if mode == "adaptive":
        masks = [mask]
        for prompt, flip in (("water in a bowl", None), (cfg.sam_prompt, 1), (cfg.sam_prompt, 0)):
            try:
                image = view if flip is None else cv2.flip(view, flip)
                other = sam.segment_water(image, prompt=prompt).mask.astype(np.uint8)
                masks.append(other if flip is None else cv2.flip(other, flip))
            except (WaterIsolationError, ShrimpModelUnavailableError):
                masks.append(np.zeros_like(mask))
        report.agreement = dice_agreement(masks)
        disk = None if bowl is None else cv2.resize(
            bowl, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        describe_mask(mask, disk, report)
        if (
            report.agreement < cfg.agreement_low or not 0.1 <= report.coverage <= 0.94
            or report.components != 1 or report.hole_fraction > 0.20
            or report.circularity < 0.35
            or (report.bowl_iou is not None and report.bowl_iou < 0.40)
        ):
            report.reason = "Water masks failed the consistency checks. Verify the full-image count."
            return fallback
        strict = (
            report.agreement >= cfg.agreement_high and report.hole_fraction <= 0.05
            and report.circularity >= 0.65 and (report.confidence or 0) >= 0.80
            and report.bowl_iou is not None and report.bowl_iou >= 0.70
        )
        report.route = "hard" if strict else "soft"
    else:
        report.route = mode

    native = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if report.route == "hard":
        report.reason = "Pixels outside the water were removed."
        gated = apply_water_gate(rgb, native)
    else:
        report.reason = "Pixels outside the water were dimmed to preserve context."
        gated = cv2.convertScaleAbs(rgb, alpha=1 - cfg.soft_alpha)
        cv2.copyTo(rgb, native, gated)
    return GateDecision(gated, native, bowl, primary.scores, report)


def review_fallback(decision: GateDecision, instances: list) -> list:
    """Audit full-frame detections before any phone-only rim exclusions."""
    report, disk = decision.report, decision.bowl
    report.raw_candidates = len(instances)
    if report.route != "fallback" or disk is None or not instances:
        return instances
    inside = []
    for instance in instances:
        x, y = instance.origin
        moments = cv2.moments(instance.mask.astype(np.uint8), binaryImage=True)
        cx = x + int(moments["m10"] / max(1, moments["m00"]))
        cy = y + int(moments["m01"] / max(1, moments["m00"]))
        if disk[cy, cx]:
            inside.append(instance)
    outside = len(instances) - len(inside)
    report.outside_fraction = outside / len(instances)
    if report.outside_fraction > 0.5:
        report.route = "abstain"
        report.reason = "Most detections fell outside the bowl. Retake the photo or count manually."
    elif report.lighting_adjusted and outside:
        # Only the optional phone pilot uses a geometric post-filter. The
        # research conditions remain matched when phone normalization is off.
        report.excluded_outside = outside
        report.reason = (
            f"Full photo checked. Excluded {outside} of {len(instances)} candidates "
            "outside the estimated bowl. Review the rim and any overlapping shrimp."
        )
        return inside
    return instances
