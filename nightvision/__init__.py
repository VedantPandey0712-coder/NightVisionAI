"""NightVision AI - adaptive low-light enhancement (ANDP)."""
from .andp import AdaptiveNightPipeline, enhance_image
from .detection import (
    DetectorBaseline,
    prepare_exdark_dataset,
    resolve_model_label,
    evaluate_detector_baseline,
    load_yolo_labels,
    run_detection_benchmark,
)
from .lighting import analyse_lighting, LightingClass
from .validation import AdaptiveValidationGate, ValidationGateResult

__all__ = [
    "AdaptiveNightPipeline",
    "enhance_image",
    "analyse_lighting",
    "LightingClass",
    "DetectorBaseline",
    "prepare_exdark_dataset",
    "resolve_model_label",
    "evaluate_detector_baseline",
    "load_yolo_labels",
    "run_detection_benchmark",
    "benchmark_models",
    "AdaptiveValidationGate",
    "ValidationGateResult",
]


def __getattr__(name):
    if name == "benchmark_models":
        from .benchmark import benchmark_models as fn
        return fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
