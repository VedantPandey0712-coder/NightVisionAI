from __future__ import annotations

import io
from pathlib import Path

import cv2
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from nightvision import AdaptiveNightPipeline, analyse_lighting

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

METHODS = ["auto", "zero_dce", "retinex", "gamma_clahe"]


@app.get("/")
def index():
    return render_template("index.html", methods=METHODS)


@app.post("/enhance")
def enhance():
    file = request.files.get("image")
    method = request.form.get("method", "auto")
    if file is None or file.filename == "":
        return render_template("index.html", methods=METHODS, error="Please upload an image."), 400

    filename = secure_filename(file.filename)
    image_bytes = file.read()
    arr = cv2.imdecode(np_from_bytes(image_bytes), cv2.IMREAD_COLOR)
    if arr is None:
        return render_template("index.html", methods=METHODS, error="Could not read the uploaded image."), 400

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
        filename=filename,
        method_used=method,
        original_data=f"data:image/png;base64,{__import__('base64').b64encode(original_png).decode('ascii')}",
        enhanced_data=f"data:image/png;base64,{__import__('base64').b64encode(enhanced_png).decode('ascii')}",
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
