from io import BytesIO
from pathlib import Path

from app import app


def test_homepage_renders_enhancement_studio():
    response = app.test_client().get("/")

    assert response.status_code == 200
    assert b"See what the" in response.data
    assert b"Enhancement method" in response.data
    assert response.data.count(b"data-sample=") == 3
    assert b"Compare original and enhanced demo output" in response.data
    assert b"How it works" in response.data
    assert b"Actual NightVision AI output" in response.data
    assert b"Maximum file size: 16 MB" in response.data
    assert b"In-memory processing</span>" in response.data
    assert b"The server may be waking up." in response.data


def test_sample_images_are_served_from_the_allowlist():
    client = app.test_client()

    response = client.get("/samples/astronaut_dark.png")
    ground_truth = client.get("/samples/astronaut_gt.png")

    assert response.status_code == 200
    assert response.mimetype == "image/png"
    assert response.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert ground_truth.status_code == 200
    assert client.get("/samples/not-a-sample.png").status_code == 404


def test_hero_demo_serves_real_before_and_after_halves():
    client = app.test_client()

    before = client.get("/demo/before.png")
    after = client.get("/demo/after.png")

    assert before.status_code == 200
    assert after.status_code == 200
    assert before.mimetype == after.mimetype == "image/png"
    assert before.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert after.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert before.data != after.data
    assert client.get("/demo/unknown.png").status_code == 404


def test_upload_renders_enhanced_image_and_analysis():
    image_path = Path(__file__).parent.parent / "samples" / "astronaut_dark.png"
    client = app.test_client()

    response = client.post(
        "/enhance",
        data={
            "image": (BytesIO(image_path.read_bytes()), "night.png"),
            "method": "auto",
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert b"Enhancement result" in response.data
    assert b"Adaptive Gamma" in response.data
    assert b"data:image/png;base64," in response.data
    assert b"Dark pixels" in response.data


def test_invalid_method_is_rejected():
    response = app.test_client().post(
        "/enhance",
        data={"method": "not-a-method"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert b"valid enhancement method" in response.data
