"""Unit and mocked API tests for the two-stage shrimp pipeline."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("AQUASCAN_ENABLE_FISH_GATE", "0")
os.environ.setdefault("AQUASCAN_ASSISTANT_FAKE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.shrimp.artifact_store import ShrimpArtifactStore  # noqa: E402
from app.services.shrimp.config import ShrimpConfig  # noqa: E402
from app.services.shrimp.errors import (  # noqa: E402
    ShrimpModelUnavailableError,
    WaterIsolationError,
)
from app.services.shrimp.image_processing import (  # noqa: E402
    apply_water_gate,
    combine_binary_masks,
    decode_image,
)
from app.services.shrimp.measurement_service import (  # noqa: E402
    calibration_scale,
    estimate_length,
)
from app.services.shrimp.router import set_shrimp_runtime_for_tests  # noqa: E402
from app.services.shrimp.sam3_service import WaterSegmentation  # noqa: E402
from app.services.shrimp.shrimp_analyzer import ShrimpAnalyzer, needs_lighting_adjustment  # noqa: E402
from app.services.shrimp.yolo_service import (  # noqa: E402
    YoloShrimpInstance,
    YoloShrimpService,
    native_mask_crop,
)
from app.services.shrimp import water_gate  # noqa: E402
from train.shrimp.evaluate_counts import summarize  # noqa: E402


def _image_bytes(size: tuple[int, int] = (120, 80)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (190, 220, 230)).save(buffer, "PNG")
    return buffer.getvalue()


class FakeSam:
    def status(self) -> dict[str, object]:
        return {
            "ready": True,
            "state": "ready",
            "model": "fake-sam3",
            "device": "cpu",
            "error": None,
        }

    def segment_water(self, rgb: np.ndarray) -> WaterSegmentation:
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        mask[5:-5, 5:-5] = 1
        return WaterSegmentation(mask=mask, scores=[0.94])


class FakeYolo:
    called = False

    def status(self) -> dict[str, object]:
        return {
            "ready": True,
            "state": "ready",
            "model": "fake-yolo11x-seg",
            "device": "cpu",
            "error": None,
        }

    def predict(self, gated_rgb: np.ndarray) -> list[YoloShrimpInstance]:
        self.called = True
        mask = np.zeros(gated_rgb.shape[:2], dtype=np.uint8)
        cv2.ellipse(mask, (55, 40), (24, 7), 15, 0, 360, 1, -1)
        return [
            YoloShrimpInstance(
                confidence=0.91,
                bounding_box=(28.0, 25.0, 82.0, 55.0),
                mask=mask.astype(bool),
            )
        ]


class FailingSam(FakeSam):
    def segment_water(self, rgb: np.ndarray) -> WaterSegmentation:
        raise WaterIsolationError("water failed")


class TrackingSam(FakeSam):
    called = False

    def segment_water(self, rgb: np.ndarray) -> WaterSegmentation:
        self.called = True
        return super().segment_water(rgb)


def _analyzer(
    *,
    sam: object | None = None,
    yolo: object | None = None,
    mode: str = "hard",
) -> ShrimpAnalyzer:
    config = ShrimpConfig(
        yolo_weights=Path("missing-test-checkpoint.pt"),
        blur_variance_threshold=0.0,
        gate_mode=mode,
    )
    return ShrimpAnalyzer(
        config=config,
        artifacts=ShrimpArtifactStore(ttl_seconds=300),
        sam_service=sam or FakeSam(),  # type: ignore[arg-type]
        yolo_service=yolo or FakeYolo(),  # type: ignore[arg-type]
    )


def test_decode_and_mask_gate_preserve_original_coordinates():
    decoded = decode_image(_image_bytes((12, 8)))
    assert decoded.rgb.shape == (8, 12, 3)
    left = np.zeros((8, 12), dtype=np.uint8)
    right = np.zeros((8, 12), dtype=np.uint8)
    left[:, :4] = 1
    right[:, 8:] = 1
    combined = combine_binary_masks([left, right], (8, 12))
    gated = apply_water_gate(decoded.rgb, combined)
    assert combined.sum() == 64
    assert np.all(gated[:, 4:8] == 0)
    assert np.all(gated[:, :4] != 0)


def test_ellipse_measurement_uses_major_axis():
    mask = np.zeros((140, 180), dtype=np.uint8)
    cv2.ellipse(mask, (90, 70), (42, 11), 25, 0, 360, 1, -1)
    measurement = estimate_length(mask)
    assert measurement.length_px == pytest.approx(84.0, abs=3.0)
    assert measurement.ellipse is not None


def test_calibration_requires_both_positive_measurements():
    assert calibration_scale(10.0, 50.0) == pytest.approx(0.2)
    assert calibration_scale(None, None) is None
    with pytest.raises(ValueError):
        calibration_scale(10.0, None)
    with pytest.raises(ValueError):
        calibration_scale(-1.0, 20.0)


def test_analyzer_counts_masks_and_writes_all_visualizations():
    analyzer = _analyzer()
    try:
        result = analyzer.analyze(
            _image_bytes(),
            reference_length_mm=10.0,
            reference_length_px=100.0,
        )
        assert result.total_shrimp == len(result.detections) == 1
        assert result.detections[0].length_px is not None
        assert result.detections[0].length_mm == pytest.approx(
            result.detections[0].length_px * 0.1, abs=0.01
        )
        for url in (
            result.images.original_url,
            result.images.water_mask_url,
            result.images.water_gated_url,
            result.images.annotated_url,
            result.detections[0].mask_url,
        ):
            _, _, analysis_id, filename = url.rsplit("/", 3)
            assert analyzer.artifacts.resolve(analysis_id, filename) is not None
    finally:
        analyzer.artifacts.close()


def test_strict_hard_gate_failure_never_calls_yolo():
    yolo = FakeYolo()
    analyzer = _analyzer(sam=FailingSam(), yolo=yolo)
    try:
        with pytest.raises(WaterIsolationError):
            analyzer.analyze(_image_bytes())
        assert yolo.called is False
    finally:
        analyzer.artifacts.close()


def test_adaptive_fallback_keeps_count_and_omits_nonexistent_water_artifacts():
    analyzer = _analyzer(sam=FailingSam(), mode="adaptive")
    try:
        result = analyzer.analyze(_image_bytes())
        assert result.gate.route == "fallback"
        assert result.total_shrimp == 1
        assert result.images.water_mask_url is None and result.images.water_gated_url is None
        assert result.warnings
    finally:
        analyzer.artifacts.close()


def test_fallback_outside_bowl_abstains_instead_of_returning_zero(monkeypatch):
    monkeypatch.setattr(water_gate, "find_bowl", lambda rgb: np.zeros(rgb.shape[:2], np.uint8))
    analyzer = _analyzer(sam=FailingSam(), mode="adaptive")
    try:
        result = analyzer.analyze(_image_bytes())
        assert result.gate.route == "abstain"
        assert result.gate.outside_fraction == 1
        assert result.total_shrimp is None
        assert not result.detections and result.average_length_px is None
    finally:
        analyzer.artifacts.close()


def test_adaptive_views_and_soft_attenuation(monkeypatch):
    rgb = np.full((180, 200, 3), 200, np.uint8)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.circle(mask, (87, 76), 58, 1, -1)
    monkeypatch.setattr(water_gate, "find_bowl", lambda rgb: mask)
    cfg = ShrimpConfig(yolo_weights=Path("test.pt"))

    class Views(FakeSam):
        def __init__(self, alternate):
            self.views = iter([mask, alternate, cv2.flip(mask, 1), cv2.flip(mask, 0)])

        def segment_water(self, rgb, *, prompt=None):
            return WaterSegmentation(next(self.views), [0.98])

    hard = water_gate.choose_gate(rgb, Views(mask), cfg)
    assert hard.report.route == "hard" and hard.report.agreement == 1
    assert hard.image[0, 0, 0] == 0 and hard.image[76, 87, 0] == 200
    soft = water_gate.choose_gate(rgb, Views(np.roll(mask, 40, axis=1)), cfg)
    assert soft.report.route == "soft"
    assert soft.image[0, 0, 0] == 80 and soft.image[76, 87, 0] == 200
    assert water_gate.dice_agreement([mask, mask * 0, mask * 0]) == 0


def test_native_crop_matches_inverse_resize_for_non_square_input():
    mask = np.zeros((64, 64), np.uint8)
    cv2.ellipse(mask, (25, 38), (10, 4), 35, 0, 360, 1, -1)
    crop, (x, y) = native_mask_crop(mask, 341, 197)
    restored = np.zeros((197, 341), np.uint8)
    restored[y:y+crop.shape[0], x:x+crop.shape[1]] = crop
    np.testing.assert_array_equal(restored, cv2.resize(mask, (341, 197), interpolation=cv2.INTER_NEAREST))
    assert crop.size < restored.size / 10


def test_checkpoint_precedence_and_threshold(monkeypatch, tmp_path):
    monkeypatch.delenv("AQUASCAN_SHRIMP_YOLO_WEIGHTS", raising=False)
    monkeypatch.delenv("AQUASCAN_SHRIMP_CONFIDENCE_THRESHOLD", raising=False)
    weights = tmp_path / "backend/train/shrimp/runs/yolo11x-seg-shrimp-public-v2/weights/best.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    config = ShrimpConfig.from_env(tmp_path)
    assert config.yolo_weights == weights and config.yolo_confidence_threshold == 0.101
    override = tmp_path / "my-own.pt"
    monkeypatch.setenv("AQUASCAN_SHRIMP_YOLO_WEIGHTS", str(override))
    assert ShrimpConfig.from_env(tmp_path).yolo_weights == override


def test_evaluation_distinguishes_missing_labels_abstention_and_zero_count():
    summary = summarize([{"polygons": 0, "count": 21}, {"polygons": 3, "count": None},
                         {"polygons": 4, "count": 0}])
    assert summary["empty_labels_for_review"] == 1
    assert summary["coverage_on_labeled"] == 0.5 and summary["mae"] == 4


def test_lighting_adjustment_is_restricted_to_dim_warm_phone_photos():
    photo = np.full((1280, 1600, 3), (123, 110, 98), dtype=np.uint8)
    assert needs_lighting_adjustment(photo)
    assert not needs_lighting_adjustment(photo[:640, :640])
    assert not needs_lighting_adjustment(photo[:, :, ::-1])


def test_phone_filter_accounts_for_raw_candidates_and_native_crop_offsets():
    disk = np.zeros((100, 100), np.uint8)
    cv2.circle(disk, (50, 50), 35, 1, -1)
    rgb = np.zeros((100, 100, 3), np.uint8)
    decision = water_gate.GateDecision(
        rgb, None, disk, [],
        water_gate.GateReport(mode="adaptive", route="fallback", reason="review",
                              lighting_adjusted=True, bowl_found=True),
    )
    candidates = [
        YoloShrimpInstance(0.4, (x, y, x + 4, y + 4), np.ones((4, 4), bool), (x, y))
        for x, y in [(3, 3), (40, 45), (50, 60)]
    ]
    kept = water_gate.review_fallback(decision, candidates)
    assert [item.origin for item in kept] == [(40, 45), (50, 60)]
    assert decision.report.raw_candidates == 3
    assert decision.report.excluded_outside == 1


def test_unavailable_sam_allows_adaptive_analysis_without_a_download():
    class OfflineSam(FakeSam):
        def status(self):
            return {**super().status(), "state": "authentication_required", "ready": False}

        def segment_water(self, rgb):
            pytest.fail("Do not download SAM or send data while offline.")

    analyzer = _analyzer(sam=OfflineSam(), mode="adaptive")
    try:
        assert analyzer.status().ready
        assert not analyzer.status().sam3.ready
        assert analyzer.analyze(_image_bytes()).gate.route == "fallback"
    finally:
        analyzer.artifacts.close()


def test_missing_yolo_checkpoint_fails_before_expensive_sam_inference():
    sam = TrackingSam()
    config = ShrimpConfig(
        yolo_weights=Path("definitely-missing-shrimp-checkpoint.pt"),
        blur_variance_threshold=0.0,
    )
    analyzer = ShrimpAnalyzer(
        config=config,
        artifacts=ShrimpArtifactStore(ttl_seconds=300),
        sam_service=sam,  # type: ignore[arg-type]
        yolo_service=YoloShrimpService(config),
    )
    try:
        with pytest.raises(ShrimpModelUnavailableError):
            analyzer.analyze(_image_bytes())
        assert sam.called is False
    finally:
        analyzer.artifacts.close()


def test_mocked_shrimp_api_and_artifact_serving():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        analyzer = _analyzer()
        set_shrimp_runtime_for_tests(analyzer)
        response = client.post(
            "/api/shrimp/analyze",
            files={"file": ("bowl.png", _image_bytes(), "image/png")},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["total_shrimp"] == 1
        assert payload["detections"][0]["class_name"] == "shrimp"

        image_response = client.get(payload["images"]["annotated_url"])
        assert image_response.status_code == 200
        assert image_response.headers["content-type"] == "image/png"
