# NightVision AI – Adaptive Low-Light Enhancement & Detection

[Live app — NightVision AI](https://nightvisionai.onrender.com/)

Major project (B.Tech CSE, PSIT Kanpur). See the synopsis for the full plan.
This repository currently contains the M1 enhancement stack and an initial M2
benchmarking scaffold for ExDark prep, detector baseline evaluation, and the
ANDP validation gate.

## How it works
1. **Analyse** – mean luminance, RMS contrast, noise sigma (`nightvision/lighting.py`).
2. **Classify** – bright / normal / dim / very_dark (thresholds tunable on ExDark validation set).
3. **Choose a path** – well-lit frames are left untouched; very dark frames get
   an adaptive shadow lift, with denoising only when measured noise warrants it.
   Other low-light frames use Zero-DCE when available, with Retinex as fallback.
4. Methods: `zero_dce` (official pretrained weights, bundled), `retinex`,
   `gamma_clahe`, and the adaptive shadow lift used by `auto` for very dark images.
5. **Benchmark** – dataset manifest + detector metrics scaffolding for YOLO26 / RT-DETR / Faster R-CNN.

## Use
```bash
pip install -r requirements.txt
python -m nightvision.cli samples/astronaut_dark.png -o out.jpg --compare
pytest -q
```

## Web app
```bash
python app.py
```
Open `http://127.0.0.1:5000` to upload an image, choose an enhancement method,
and compare the original with its enhanced result.

```python
import cv2
from nightvision import enhance_image
img = cv2.imread("samples/astronaut_dark.png")
out = enhance_image(img)
cv2.imwrite("out.jpg", out)
```

## M2 starter utilities
```python
from nightvision import prepare_exdark_dataset, evaluate_detector_baseline, AdaptiveValidationGate, benchmark_models

manifest = prepare_exdark_dataset("/path/to/ExDark")
print(manifest["num_images"], manifest["classes"])

# build a lightweight validation gate for enhancement decisions
vg = AdaptiveValidationGate()
print(vg.should_enhance("very_dark", detector_confidence=0.20, delta_map=0.05))

# benchmark multiple detector baselines on the same dataset
rows = benchmark_models("/path/to/ExDark", model_names=["YOLO26", "RT-DETR"], enhancement="none")
print(rows[0]["metrics"])
```
```bash
python -m nightvision.benchmark --dataset /path/to/ExDark --model YOLO26 --model RT-DETR --enhancement none
```

## Roadmap (from synopsis)
- [x] M1 Enhancer + lighting analysis + CLI + tests
- [x] M2 ExDark prep + evaluation scaffold + validation gate + per-class thresholds
- [ ] M3 Django REST + React side-by-side viewer, history, analytics
- [ ] M4 Video (ByteTrack, Celery/Redis), PDF reports, Docker
Zero-DCE weights: official repo (Li-Chongyi/Zero-DCE), check its licence before redistribution.

## Deploy on Vercel

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FVedantPandey0712-coder%2FNightVisionAI)

To create a new deployment, select **Deploy with Vercel** above and follow
the prompts. Vercel will install the dependencies and run the Flask app using
its Python runtime. To redeploy, push your changes to the connected repository.
