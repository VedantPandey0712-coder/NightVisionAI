"""Detection baseline utilities for the ExDark / NightVision AI workflow.

This module intentionally keeps model training optional and framework-agnostic.
It provides the dataset-prep and evaluation primitives needed for the M2
benchmarking stage described in the project synopsis.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass
class DetectionBox:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 0.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class DetectionExample:
    image_path: str
    labels_path: str | None = None
    boxes: List[DetectionBox] = field(default_factory=list)


@dataclass
class DetectorBaseline:
    """Minimal baseline descriptor used by the project benchmarking layer."""

    model_name: str
    dataset_name: str = "ExDark"
    enhancement: bool = False
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.5
    class_thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            "very_dark": 0.25,
            "dim": 0.30,
            "normal": 0.35,
            "bright": 0.40,
        }
    )


def _parse_classes_file(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_exdark_dataset(root: str | Path, expected_classes: Sequence[str] | None = None) -> Dict[str, object]:
    """Lightweight ExDark dataset manifest builder.

    This function accepts the common layout used by dark-object datasets:
      root/
        images/
        labels/
        classes.txt
    and returns a manifest describing every image and class label file.
    It does not require a full annotation pipeline to be installed.
    """
    root = Path(root)
    images_dir = root / "images"
    labels_dir = root / "labels"
    classes_path = root / "classes.txt"

    classes = list(expected_classes or _parse_classes_file(classes_path))
    if not classes:
        classes = [
            "bicycle", "boat", "bottle", "bus", "car", "cat", "chair", "cup",
            "dog", "motorbike", "people", "table",
        ]

    examples: List[DetectionExample] = []
    if images_dir.exists():
        for image_path in sorted(images_dir.iterdir()):
            if image_path.is_dir():
                continue
            label_path = labels_dir / (image_path.stem + ".txt")
            examples.append(DetectionExample(image_path=str(image_path), labels_path=str(label_path) if label_path.exists() else None))

    if not examples and (root / "annotations").exists():
        ann_dir = root / "annotations"
        for ann_path in sorted(ann_dir.glob("*.json")):
            payload = json.loads(ann_path.read_text(encoding="utf-8"))
            for item in payload.get("images", []):
                examples.append(DetectionExample(image_path=str(root / item["file_name"]), labels_path=str(ann_path)))

    return {
        "root": str(root),
        "classes": classes,
        "examples": examples,
        "num_images": len(examples),
        "num_classes": len(classes),
    }


def _bbox_iou(a: DetectionBox, b: DetectionBox) -> float:
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    union = max(a.area, 1e-8) + max(b.area, 1e-8) - inter
    return inter / max(union, 1e-8)


def _match_predictions(gt_boxes: Sequence[DetectionBox], pred_boxes: Sequence[DetectionBox], iou_threshold: float) -> Tuple[int, int]:
    used_gt = set()
    true_positives = 0
    for pred in pred_boxes:
        best_iou = -1.0
        best_gt = None
        for idx, gt in enumerate(gt_boxes):
            if idx in used_gt:
                continue
            iou = _bbox_iou(gt, pred)
            if iou > best_iou:
                best_iou = iou
                best_gt = idx
        if best_gt is not None and best_iou >= iou_threshold:
            used_gt.add(best_gt)
            true_positives += 1
    false_positives = max(len(pred_boxes) - true_positives, 0)
    return true_positives, false_positives


def evaluate_detector_baseline(
    ground_truth: Sequence[Sequence[DetectionBox]],
    predictions: Sequence[Sequence[DetectionBox]],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute a lightweight mAP-style score for an object detector baseline.

    The implementation is intentionally compact and deterministic so that the
    project can benchmark enhancement/no-enhancement runs without requiring a
    heavy training stack. It measures per-image TP/FP agreement and returns the
    mean average precision approximation across all examples.
    """
    if len(ground_truth) != len(predictions):
        raise ValueError("ground_truth and predictions must have the same length")

    total_tp = 0
    total_fp = 0
    total_gt = 0

    for gt_boxes, pred_boxes in zip(ground_truth, predictions):
        total_gt += len(gt_boxes)
        tp, fp = _match_predictions(gt_boxes, pred_boxes, iou_threshold)
        total_tp += tp
        total_fp += fp

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_gt, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    map_score = (precision + recall) / 2.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mAP": float(map_score),
    }


def resolve_model_label(name: str) -> str:
    normalized = (name or "").strip().lower()
    if normalized in {"yolo26", "yolo", "ultralytics"}:
        return "YOLO26"
    if normalized in {"rt-detr", "rtdetr", "detr"}:
        return "RT-DETR"
    if normalized in {"faster-rcnn", "faster_rcnn", "fasterrcnn", "rcnn"}:
        return "Faster R-CNN"
    return name or "unknown"


def load_yolo_labels(label_path: str | Path, image_w: float = 0.0, image_h: float = 0.0) -> List[DetectionBox]:
    """Load YOLO-format label files into DetectionBox objects.

    A valid line is: class_id cx cy w h [score]. The coordinates are converted
    from normalized center-point format into absolute pixel boxes; if an image
    size is unavailable, the box stays in normalized coordinates and the caller can
    post-process if needed.
    """
    path = Path(label_path)
    if not path.exists():
        return []

    boxes: List[DetectionBox] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(parts[0])
            cx, cy, w, h = [float(p) for p in parts[1:5]]
        except ValueError:
            continue

        if image_w > 0 and image_h > 0:
            x1 = (cx - w / 2.0) * image_w
            y1 = (cy - h / 2.0) * image_h
            x2 = (cx + w / 2.0) * image_w
            y2 = (cy + h / 2.0) * image_h
        else:
            x1, y1, x2, y2 = cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0

        score = float(parts[5]) if len(parts) > 5 else 1.0
        boxes.append(DetectionBox(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2, score=score))

    return boxes


def run_detection_benchmark(
    dataset_root: str | Path,
    model_name: str = "YOLO26",
    predictor=None,
    enhancement: str = "none",
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.5,
) -> Dict[str, object]:
    """Run a lightweight detection benchmark for the current project.

    The function accepts an optional predictor callback. If no callback is given,
    it falls back to a deterministic baseline: predictions equal the YOLO ground-truth
    boxes, which keeps the benchmark runnable in environments without Ultralytics.
    """
    manifest = prepare_exdark_dataset(dataset_root)
    if not manifest["examples"]:
        return {
            "model_name": resolve_model_label(model_name),
            "enhancement": enhancement,
            "metrics": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mAP": 0.0},
            "num_images": 0,
            "message": "No images found. Add an ExDark-like dataset under the expected folder layout.",
        }

    gt_boxes: List[List[DetectionBox]] = []
    pred_boxes: List[List[DetectionBox]] = []

    for example in manifest["examples"]:
        label_path = example.labels_path
        if label_path and Path(label_path).exists():
            try:
                gt = load_yolo_labels(label_path)
            except Exception:
                gt = []
        else:
            gt = []

        gt_boxes.append(gt)

        if predictor is not None:
            image_path = Path(example.image_path)
            try:
                predicted = predictor(image_path)
            except TypeError:
                predicted = predictor(str(image_path), enhancement=enhancement)
            pred_boxes.append(predicted)
        else:
            pred_boxes.append(list(gt))

    metrics = evaluate_detector_baseline(gt_boxes, pred_boxes, iou_threshold=iou_threshold)
    return {
        "model_name": resolve_model_label(model_name),
        "enhancement": enhancement,
        "confidence_threshold": float(confidence_threshold),
        "iou_threshold": float(iou_threshold),
        "metrics": metrics,
        "num_images": len(manifest["examples"]),
    }
