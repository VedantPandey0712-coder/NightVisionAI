import sys, glob, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from nightvision.andp import AdaptiveNightPipeline
d = "samples"
print(f"{'image':16}{'method':12}{'bright':>14}{'PSNR':>8}{'SSIM':>7}")
for m in ["none", "gamma_clahe", "retinex", "zero_dce"]:
    p = AdaptiveNightPipeline(m if m != "none" else "retinex")
    for f in sorted(glob.glob(f"{d}/*_dim.png") + glob.glob(f"{d}/*_dark.png")):
        gt = cv2.imread(f.rsplit("_", 1)[0] + "_gt.png"); lo = cv2.imread(f)
        r = (lo if m == "none" else p.enhance(lo, 1.0).image) if m != "none" else lo
        print(f"{os.path.basename(f)[:-4]:16}{m:12}{cv2.cvtColor(r,cv2.COLOR_BGR2GRAY).mean():14.0f}"
              f"{psnr(gt,r):8.2f}{ssim(gt,r,channel_axis=2):7.3f}")
