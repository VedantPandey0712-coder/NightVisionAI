"""Benchmark CLI for the NightVision AI detection stage.

This script provides a lightweight, practical test harness for the M2 project
milestone. It is intentionally model-agnostic: it can evaluate a real detector
callback if provided, or fall back to the ground-truth labels to verify the
benchmark flow in a clean environment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

from .detection import run_detection_benchmark


def _pretty_metric_table(rows: Sequence[Dict[str, object]]) -> str:
    headers = ["model", "enhancement", "precision", "recall", "f1", "mAP", "images"]
    widths = {name: len(name) for name in headers}
    for row in rows:
        values = [
            str(row["model_name"]),
            str(row["enhancement"]),
            f"{row['metrics']['precision']:.3f}",
            f"{row['metrics']['recall']:.3f}",
            f"{row['metrics']['f1']:.3f}",
            f"{row['metrics']['mAP']:.3f}",
            str(row["num_images"]),
        ]
        for idx, value in enumerate(values):
            widths[headers[idx]] = max(widths[headers[idx]], len(value))

    line = "  ".join(headers[i].ljust(widths[headers[i]]) for i in range(len(headers)))
    rows_out = [line, "  ".join("-" * widths[h] for h in headers)]
    for row in rows:
        values = [
            str(row["model_name"]),
            str(row["enhancement"]),
            f"{row['metrics']['precision']:.3f}",
            f"{row['metrics']['recall']:.3f}",
            f"{row['metrics']['f1']:.3f}",
            f"{row['metrics']['mAP']:.3f}",
            str(row["num_images"]),
        ]
        rows_out.append("  ".join(values[i].ljust(widths[headers[i]]) for i in range(len(headers))))
    return "\n".join(rows_out)


def benchmark_models(
    dataset_root: str | Path,
    model_names: Iterable[str] = ("YOLO26", "RT-DETR", "Faster R-CNN"),
    enhancement: str = "none",
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    predictor: Callable | None = None,
) -> List[Dict[str, object]]:
    """Evaluate multiple model baselines over the same dataset."""
    rows: List[Dict[str, object]] = []
    for model_name in model_names:
        summary = run_detection_benchmark(
            dataset_root=dataset_root,
            model_name=model_name,
            predictor=predictor,
            enhancement=enhancement,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
        )
        rows.append(summary)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the NightVision AI benchmark harness")
    ap.add_argument("--dataset", required=True, help="Path to the ExDark-like dataset root")
    ap.add_argument("--model", action="append", default=[], help="Model name (repeatable). Defaults: YOLO26, RT-DETR, Faster R-CNN")
    ap.add_argument("--enhancement", choices=["none", "zero_dce", "retinex", "gamma_clahe"], default="none")
    ap.add_argument("--confidence-threshold", type=float, default=0.25)
    ap.add_argument("--iou-threshold", type=float, default=0.5)
    ap.add_argument("--json", type=str, default=None, help="Optional file to dump benchmark JSON")
    args = ap.parse_args()

    models = args.model or ["YOLO26", "RT-DETR", "Faster R-CNN"]
    rows = benchmark_models(
        dataset_root=args.dataset,
        model_names=models,
        enhancement=args.enhancement,
        confidence_threshold=args.confidence_threshold,
        iou_threshold=args.iou_threshold,
    )

    print(_pretty_metric_table(rows))

    if args.json:
        out = Path(args.json)
        out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved JSON summary to {out}")


if __name__ == "__main__":
    main()
