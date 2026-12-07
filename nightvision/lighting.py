"""Frame analysis: brightness, contrast, noise -> lighting class (ANDP step i-ii)."""
from dataclasses import dataclass, asdict
from enum import Enum

import cv2
import numpy as np


class LightingClass(str, Enum):
    BRIGHT = "bright"
    NORMAL = "normal"
    DIM = "dim"
    VERY_DARK = "very_dark"


# Mean-luminance thresholds on a 0-255 scale. Defaults are sensible starting
# points; tune them on the ExDark validation split (see docs/TRAINING.md).
DEFAULT_THRESHOLDS = {"very_dark": 35.0, "dim": 85.0, "normal": 170.0}


@dataclass
class LightingStats:
    mean_luminance: float
    rms_contrast: float
    noise_sigma: float
    dark_pixel_ratio: float
    lighting_class: LightingClass

    def to_dict(self):
        d = asdict(self)
        d["lighting_class"] = self.lighting_class.value
        return d


def estimate_noise(gray: np.ndarray) -> float:
    """Immerkaer fast noise-sigma estimate (works on 8-bit grayscale)."""
    g = gray.astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    h, w = g.shape
    if h < 3 or w < 3:
        return 0.0
    r = np.abs(cv2.filter2D(g, -1, k)[1:-1, 1:-1]).sum()
    return float(r * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))


def classify(mean_lum: float, thresholds=None) -> LightingClass:
    t = thresholds or DEFAULT_THRESHOLDS
    if mean_lum < t["very_dark"]:
        return LightingClass.VERY_DARK
    if mean_lum < t["dim"]:
        return LightingClass.DIM
    if mean_lum < t["normal"]:
        return LightingClass.NORMAL
    return LightingClass.BRIGHT


def analyse_lighting(bgr: np.ndarray, thresholds=None) -> LightingStats:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    return LightingStats(
        mean_luminance=mean,
        rms_contrast=float(gray.std()),
        noise_sigma=estimate_noise(gray),
        dark_pixel_ratio=float((gray < 40).mean()),
        lighting_class=classify(mean, thresholds),
    )
