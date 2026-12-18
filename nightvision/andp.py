"""Adaptive Night Detection Pipeline (ANDP) - enhancement side.

Per image: analyse -> classify -> choose enhancement path/strength -> denoise
-> optional validation gate. Detection + per-class thresholds plug in via
`nightvision.detect` (next milestone).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .lighting import LightingClass, LightingStats, analyse_lighting
from .enhance.classical import (
    adaptive_gamma_lift,
    denoise,
    gamma_clahe_enhance,
    lift_to_target,
    retinex_enhance,
)

# Default policy per lighting class: (enhancement strength 0..1, denoise?)
# strength 0 => skip enhancement (validation gate decides this from data).
DEFAULT_POLICY = {
    LightingClass.BRIGHT: (0.0, False),
    LightingClass.NORMAL: (0.0, False),
    LightingClass.DIM: (0.6, False),
    LightingClass.VERY_DARK: (1.0, True),
}

# Per-lighting-class detection confidence thresholds (tune on validation set).
DEFAULT_CONF = {
    LightingClass.BRIGHT: 0.40, LightingClass.NORMAL: 0.35,
    LightingClass.DIM: 0.30, LightingClass.VERY_DARK: 0.25,
}


@dataclass
class EnhanceResult:
    image: np.ndarray
    stats: LightingStats
    method: str
    strength: float
    denoised: bool
    after: LightingStats = None
    steps: list = field(default_factory=list)


class AdaptiveNightPipeline:
    def __init__(self, method: str = "auto", policy=None, thresholds=None, device=None):
        """Auto uses a shadow lift for very dark images and Zero-DCE otherwise."""
        self.policy = policy or DEFAULT_POLICY
        self.thresholds = thresholds
        self.method = method
        self._zdce = None
        self._device = device

    def _zero_dce(self):
        if self._zdce is None:
            from .enhance.zero_dce import ZeroDCE
            self._zdce = ZeroDCE(device=self._device)
        return self._zdce

    def _run(self, bgr, method, strength):
        if method == "zero_dce":
            return self._zero_dce()(bgr, strength=strength)
        if method == "retinex":
            return retinex_enhance(bgr, gain=strength)
        if method == "gamma_clahe":
            blend = gamma_clahe_enhance(bgr)
            return cv2.addWeighted(bgr, 1 - strength, blend, strength, 0)
        if method == "adaptive_gamma":
            blend = adaptive_gamma_lift(bgr)
            return cv2.addWeighted(bgr, 1 - strength, blend, strength, 0)
        raise ValueError(f"unknown method {method}")

    def enhance(self, bgr: np.ndarray, force_strength: float = None) -> EnhanceResult:
        stats = analyse_lighting(bgr, self.thresholds)
        strength, do_dn = self.policy[stats.lighting_class]
        if force_strength is not None:
            strength, do_dn = force_strength, force_strength > 0 and stats.noise_sigma > 2
        method = self.method
        if method == "auto":
            if stats.lighting_class == LightingClass.VERY_DARK:
                method = "adaptive_gamma"
                do_dn = stats.noise_sigma > 2
            else:
                try:
                    self._zero_dce(); method = "zero_dce"
                except Exception:
                    method = "retinex"
        if strength <= 0:
            return EnhanceResult(bgr.copy(), stats, "none", 0.0, False, stats, ["skipped: already well lit"])
        steps = [f"class={stats.lighting_class.value}", f"{method}@{strength:.2f}"]
        src = bgr
        if do_dn:
            # light pre-denoise: curves multiply noise, so remove some first
            src = denoise(bgr, stats.noise_sigma * 0.5, 0.6)
            steps.append(f"pre-denoise(sigma={stats.noise_sigma:.1f})")
        out = self._run(src, method, strength)
        if strength >= 1.0 and method != "adaptive_gamma":
            out = lift_to_target(out)
            steps.append("lift-to-target")
        if do_dn:
            # main denoise AFTER brightening, sized by the noise now present
            sigma = analyse_lighting(out).noise_sigma
            out = denoise(out, sigma)
            steps.append(f"denoise(sigma={sigma:.1f})")
        return EnhanceResult(out, stats, method, strength, do_dn, analyse_lighting(out), steps)


def enhance_image(bgr: np.ndarray, method: str = "auto") -> np.ndarray:
    """One-liner: enhance any night image."""
    return AdaptiveNightPipeline(method).enhance(bgr).image
