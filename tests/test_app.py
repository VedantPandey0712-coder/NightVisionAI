from io import BytesIO
from pathlib import Path

from app import app


def test_homepage_renders_enhancement_studio():
    response = app.test_client().get("/")

    assert response.status_code == 200
    assert b"See what the" in response.data
    assert b"Enhancement method" in response.data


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
