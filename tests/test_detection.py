import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nightvision import (
    AdaptiveValidationGate,
    evaluate_detector_baseline,
    prepare_exdark_dataset,
    run_detection_benchmark,
)
from nightvision.detection import DetectionBox


def test_prepare_exdark_dataset_builds_manifest(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    (images_dir / "frame_001.jpg").write_bytes(b"img")
    (labels_dir / "frame_001.txt").write_text("0 0.1 0.2 0.3 0.4\n")
    (tmp_path / "classes.txt").write_text("car\npeople\n")

    manifest = prepare_exdark_dataset(tmp_path)

    assert manifest["num_images"] == 1
    assert manifest["classes"] == ["car", "people"]
    assert manifest["examples"][0].image_path.endswith("frame_001.jpg")


def test_evaluate_detector_baseline_returns_valid_metrics():
    gt = [
        [DetectionBox(0, 0.0, 0.0, 10.0, 10.0)],
        [DetectionBox(1, 5.0, 5.0, 15.0, 15.0)],
    ]
    pred = [
        [DetectionBox(0, 0.0, 0.0, 10.0, 10.0, score=0.9)],
        [DetectionBox(1, 10.0, 10.0, 20.0, 20.0, score=0.6)],
    ]

    metrics = evaluate_detector_baseline(gt, pred, iou_threshold=0.5)

    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["mAP"] <= 1.0
    assert metrics["mAP"] > 0.0


def test_validation_gate_recommends_enhancement_for_low_confidence():
    gate = AdaptiveValidationGate()
    result = gate.compare(0.78, 0.70, "very_dark", 0.20)

    assert result.should_enhance is True
    assert result.decision == "enhance"
    assert result.delta_map < 0.0


def test_run_detection_benchmark_returns_summary_for_dataset(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    (images_dir / "img_001.jpg").write_bytes(b"fake")
    (labels_dir / "img_001.txt").write_text("0 0.50 0.50 0.20 0.20\n")
    (tmp_path / "classes.txt").write_text("car\n")

    summary = run_detection_benchmark(tmp_path, model_name="YOLO26", enhancement="none")

    assert summary["num_images"] == 1
    assert summary["model_name"] == "YOLO26"
    assert 0.0 <= summary["metrics"]["mAP"] <= 1.0
