"""Simulate night photos from well-lit ones (gamma + gain + Poisson/read noise)."""
import sys, cv2, numpy as np
from skimage import data

def darken(bgr, level, seed=0):
    rng = np.random.default_rng(seed)
    x = (bgr / 255.0) ** 2.2 * level            # dark linear light
    photons = rng.poisson(x * 60) / 60.0         # shot noise
    x = photons + rng.normal(0, 0.004, x.shape)  # read noise
    return (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)

def build(outdir):
    imgs = {"astronaut": data.astronaut(), "chelsea": data.chelsea(), "coffee": data.coffee()}
    for n, rgb in imgs.items():
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"{outdir}/{n}_gt.png", bgr)
        for lv, tag in [(0.15, "dim"), (0.03, "dark")]:
            cv2.imwrite(f"{outdir}/{n}_{tag}.png", darken(bgr, lv))

if __name__ == "__main__":
    build(sys.argv[1])
