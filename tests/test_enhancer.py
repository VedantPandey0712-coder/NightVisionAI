import os, sys
import cv2, numpy as np, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nightvision import AdaptiveNightPipeline, analyse_lighting, LightingClass

S = os.path.join(os.path.dirname(__file__), "..", "samples")
def load(n): return cv2.imread(os.path.join(S, n))

def test_classification():
    assert analyse_lighting(load("chelsea_dark.png")).lighting_class == LightingClass.VERY_DARK
    assert analyse_lighting(load("chelsea_dim.png")).lighting_class == LightingClass.DIM
    assert analyse_lighting(load("chelsea_gt.png")).lighting_class in (LightingClass.NORMAL, LightingClass.BRIGHT)

@pytest.mark.parametrize("m", ["zero_dce", "retinex", "gamma_clahe"])
@pytest.mark.parametrize("f", ["astronaut_dark.png", "coffee_dim.png"])
def test_enhancement_brightens_and_keeps_shape(m, f):
    img = load(f); r = AdaptiveNightPipeline(m).enhance(img)
    assert r.image.shape == img.shape and r.image.dtype == np.uint8
    assert r.after.mean_luminance > r.stats.mean_luminance * 1.5

def test_well_lit_image_is_left_alone():
    img = load("astronaut_gt.png"); r = AdaptiveNightPipeline("zero_dce").enhance(img)
    assert r.method == "none" and np.array_equal(r.image, img)

def test_odd_sizes_and_grayscale_like():
    img = (np.random.default_rng(0).random((37, 53, 3)) * 20).astype(np.uint8)
    assert AdaptiveNightPipeline("zero_dce").enhance(img).image.shape == img.shape
