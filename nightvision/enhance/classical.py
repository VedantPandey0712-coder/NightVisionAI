"""Classical, dependency-light enhancers (fallback + building blocks)."""
import cv2
import numpy as np


def _gauss(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def retinex_enhance(bgr: np.ndarray, sigmas=(15, 80, 250), gain: float = 1.0) -> np.ndarray:
    """Multi-scale Retinex on the V channel; colours kept via HSV."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32) + 1.0
    msr = sum(np.log(v) - np.log(_gauss(v, s) + 1.0) for s in sigmas) / len(sigmas)
    lo, hi = np.percentile(msr, (1, 99))
    norm = np.clip((msr - lo) / max(hi - lo, 1e-6), 0, 1)
    new_v = (1 - gain) * (v - 1) / 255.0 + gain * norm
    hsv[..., 2] = np.clip(new_v * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def gamma_clahe_enhance(bgr: np.ndarray, target_mean: float = 110.0, clip: float = 2.5) -> np.ndarray:
    """Auto-gamma towards a target brightness, then CLAHE on luminance."""
    gray_mean = max(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean(), 1.0) / 255.0
    gamma = np.clip(np.log(target_mean / 255.0) / np.log(gray_mean), 0.2, 1.0)
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    out = cv2.LUT(bgr, lut)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clip, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def adaptive_gamma_lift(bgr: np.ndarray, target_percentile: float = 110.0) -> np.ndarray:
    """Lift deep shadows while retaining highlight detail and color balance."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    shadow_level = float(np.percentile(gray, 95))
    if shadow_level <= 0 or shadow_level >= target_percentile:
        return bgr.copy()

    gamma = np.clip(
        np.log(target_percentile / 255.0) / np.log(shadow_level / 255.0),
        0.2,
        1.0,
    )
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(bgr, lut)


def denoise(bgr: np.ndarray, sigma: float, strength: float = 1.0) -> np.ndarray:
    """Noise-adaptive denoise in YCrCb.

    Low-light noise is mostly *chroma* speckle, so chroma is smoothed hard
    (guided by luminance edges) while luminance gets a gentler non-local-means
    pass that keeps texture. Strength follows the estimated noise sigma.
    """
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycc)
    h = float(np.clip(sigma * 0.55 * strength, 3, 22))
    y = cv2.fastNlMeansDenoising(y, None, h, 7, 21)
    k = 2 * int(np.clip(sigma / 4, 2, 7)) + 1
    for _ in range(2):  # joint-bilateral-like: bilateral on chroma
        cr = cv2.bilateralFilter(cr, k, 40, k)
        cb = cv2.bilateralFilter(cb, k, 40, k)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


def lift_to_target(bgr: np.ndarray, target_mean: float = 105.0, min_gamma: float = 0.55) -> np.ndarray:
    """If the image is still dimmer than target, apply a bounded gamma lift."""
    m = max(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean(), 1.0) / 255.0
    if m * 255 >= target_mean:
        return bgr
    g = float(np.clip(np.log(target_mean / 255.0) / np.log(m), min_gamma, 1.0))
    lut = (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8)
    return cv2.LUT(bgr, lut)
