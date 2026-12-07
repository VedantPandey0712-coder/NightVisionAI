"""CLI:  python -m nightvision.cli input.jpg [-o out.jpg] [--method auto] [--compare]"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from .andp import AdaptiveNightPipeline


def main():
    ap = argparse.ArgumentParser(description="NightVision AI image enhancer")
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--method", default="auto", choices=["auto", "zero_dce", "retinex", "gamma_clahe"])
    ap.add_argument("--strength", type=float, default=None, help="override adaptive strength 0..1")
    ap.add_argument("--compare", action="store_true", help="save side-by-side original|enhanced")
    a = ap.parse_args()
    img = cv2.imread(a.input)
    if img is None:
        raise SystemExit(f"cannot read {a.input}")
    r = AdaptiveNightPipeline(a.method).enhance(img, a.strength)
    out = np.hstack([img, r.image]) if a.compare else r.image
    dst = a.output or str(Path(a.input).with_suffix("")) + "_enhanced.jpg"
    cv2.imwrite(dst, out)
    print(f"{r.stats.lighting_class.value}: brightness {r.stats.mean_luminance:.0f} -> "
          f"{r.after.mean_luminance:.0f} | {' | '.join(r.steps)} | saved {dst}")


if __name__ == "__main__":
    main()
