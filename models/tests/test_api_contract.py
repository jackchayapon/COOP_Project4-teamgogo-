import base64
import io

from fastapi import Request
from fastapi.testclient import TestClient
from PIL import Image

from shared.api import create_app, parse_image_request
from shared.contracts import success_response


def _png_data_url() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _test_app():
    app = create_app("Contract test", "fake", service_name="contract-test")

    @app.post("/api/v1/images")
    async def images(request: Request):
        image = await parse_image_request(request)
        try:
            return success_response(request, {"size": image.path.stat().st_size}, service="contract-test", model="fake")
        finally:
            image.cleanup()

    return app


def test_json_base64_success_contract(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "10")
    client = TestClient(_test_app())

    response = client.post(
        "/api/v1/images",
        json={"image": _png_data_url()},
        headers={"X-Request-ID": "req_test123"},
    )

    assert response.status_code == 200
    assert response.json()["meta"]["request_id"] == "req_test123"
    assert response.json()["meta"]["api_version"] == "v1"
    assert response.headers["X-Request-ID"] == "req_test123"


def test_multipart_image_success(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "10")
    client = TestClient(_test_app())
    raw = base64.b64decode(_png_data_url().split(",", 1)[1])

    response = client.post(
        "/api/v1/images",
        files={"image": ("sample.png", raw, "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["data"]["size"] == len(raw)


def test_invalid_base64_has_debuggable_error(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "10")
    client = TestClient(_test_app())

    response = client.post("/api/v1/images", json={"image": "not-base64!"})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "INVALID_IMAGE_BASE64"
    assert error["request_id"].startswith("req_")
    assert error["details"][0]["field"] == "image"


def test_rate_limit_returns_429_and_headers(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "1")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
    client = TestClient(_test_app())

    assert client.post("/api/v1/images", json={"image": _png_data_url()}).status_code == 200
    response = client.post("/api/v1/images", json={"image": _png_data_url()})

    assert response.status_code == 429
    assert response.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert response.headers["Retry-After"]
    assert response.headers["X-RateLimit-Remaining"] == "0"
