"""Validation utilities for the ANDP enhancement decision gate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class ValidationGateResult:
    should_enhance: bool
    decision: str
    confidence: float
    delta_map: float = 0.0


class AdaptiveValidationGate:
    """Heuristic gate used to decide whether enhancement is worth running.

    It captures the project's core M2 idea: enhancement decisions are driven by
    lighting class and per-class detection confidence, rather than a single global
    rule.
    """

    def __init__(self, thresholds: Dict[str, float] | None = None):
        self.thresholds = thresholds or {
            "very_dark": 0.25,
            "dim": 0.30,
            "normal": 0.35,
            "bright": 0.40,
        }

    def should_enhance(self, lighting_class: str, detector_confidence: float, delta_map: float = 0.0) -> ValidationGateResult:
        threshold = self.thresholds.get(str(lighting_class), self.thresholds["normal"])
        should = detector_confidence < threshold or delta_map < 0.0
        if should:
            decision = "enhance"
        else:
            decision = "skip"
        return ValidationGateResult(
            should_enhance=should,
            decision=decision,
            confidence=float(detector_confidence),
            delta_map=float(delta_map),
        )

    def compare(self, baseline_map: float, enhanced_map: float, lighting_class: str, detector_confidence: float) -> ValidationGateResult:
        delta = enhanced_map - baseline_map
        result = self.should_enhance(lighting_class, detector_confidence, delta)
        result.delta_map = delta
        return result
