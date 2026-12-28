from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import cv2
from flask import Flask, abort, render_template, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from nightvision import AdaptiveNightPipeline, analyse_lighting

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

METHODS = ["auto", "zero_dce", "retinex", "gamma_clahe"]
SAMPLE_IMAGES = {
    f"{subject}_{condition}.png"
    for subject in ("astronaut", "chelsea", "coffee")
    for condition in ("dark", "gt")
}


@app.get("/")
def index():
    return render_template("index.html", methods=METHODS, selected_method="auto")


@app.get("/samples/<filename>")
def sample_image(filename):
    if filename not in SAMPLE_IMAGES:
        abort(404)
    return send_from_directory(Path(__file__).parent / "samples", filename, mimetype="image/png")


@app.get("/demo/<side>.png")
def demo_image(side):
    if side not in ("before", "after"):
        abort(404)

    demo_path = Path(__file__).parent / "output_demo.jpg"
    image = cv2.imread(str(demo_path), cv2.IMREAD_COLOR)
    if image is None:
        abort(404)
    midpoint = image.shape[1] // 2
    half = image[:, :midpoint] if side == "before" else image[:, midpoint:]
    success, encoded = cv2.imencode(".png", half)
    if not success:
        raise ValueError("Demo image encoding failed")
    return send_file(BytesIO(encoded.tobytes()), mimetype="image/png", max_age=3600)


@app.post("/enhance")
def enhance():
    file = request.files.get("image")
    method = request.form.get("method", "auto")
    if method not in METHODS:
        return render_template(
            "index.html",
            methods=METHODS,
            selected_method="auto",
            error="Please choose a valid enhancement method.",
        ), 400

    if file is None or file.filename == "":
        return render_template(
            "index.html",
            methods=METHODS,
            selected_method=method,
            error="Please upload an image.",
        ), 400

    filename = secure_filename(file.filename)
    image_bytes = file.read()
    arr = cv2.imdecode(np_from_bytes(image_bytes), cv2.IMREAD_COLOR)
    if arr is None:
        return render_template(
            "index.html",
            methods=METHODS,
            selected_method=method,
            error="Could not read the uploaded image.",
        ), 400

    pipeline = AdaptiveNightPipeline(method=method)
    result = pipeline.enhance(arr)

    original_bgr = arr
    enhanced_bgr = result.image
    stats = analyse_lighting(original_bgr)

    def encode_png(bgr):
        success, buffer = cv2.imencode(".png", bgr)
        if not success:
            raise ValueError("Image encoding failed")
        return buffer.tobytes()

    original_png = encode_png(original_bgr)
    enhanced_png = encode_png(enhanced_bgr)

    return render_template(
        "index.html",
        methods=METHODS,
        selected_method=method,
        filename=filename,
        original_data=f"data:image/png;base64,{base64.b64encode(original_png).decode('ascii')}",
        enhanced_data=f"data:image/png;base64,{base64.b64encode(enhanced_png).decode('ascii')}",
        stats=stats,
        result=result,
        brightness_before=f"{stats.mean_luminance:.1f}",
        brightness_after=f"{result.after.mean_luminance:.1f}",
        lighting_class=stats.lighting_class.value,
    )


def np_from_bytes(data: bytes):
    import numpy as np
    return np.frombuffer(data, dtype=np.uint8)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
