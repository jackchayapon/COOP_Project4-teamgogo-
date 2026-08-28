from fastapi.testclient import TestClient

from services.gateway import main as gateway
from shared.contracts import ModelAPIError


client = TestClient(gateway.app)


def _not_ready(base_url: str, *, request_id: str, timeout: float) -> None:
    raise ModelAPIError(
        503,
        "UPSTREAM_NOT_READY",
        "A required upstream model service is not ready.",
        details=[{"upstream": base_url, "reason": f"{base_url} refused the connection"}],
    )


def test_gateway_readiness_is_degraded_when_one_optional_pipeline_is_down(monkeypatch):
    monkeypatch.setenv("GATEWAY_ENABLED_PIPELINES", "ocr-custom,image-verification")
    monkeypatch.delenv("GATEWAY_REQUIRED_PIPELINES", raising=False)

    def probe(base_url: str, *, request_id: str, timeout: float) -> None:
        if base_url == gateway.IMAGE_VERIFICATION_URL:
            _not_ready(base_url, request_id=request_id, timeout=timeout)

    monkeypatch.setattr(gateway, "get_readiness", probe)
    response = client.get("/api/v1/readiness")

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["status"] == "degraded"
    assert data["summary"] == {
        "enabled": 2,
        "ready": 1,
        "not_ready": 1,
        "required_not_ready": [],
    }
    statuses = {service["name"]: service["status"] for service in data["services"]}
    assert statuses == {"ocr-custom": "ready", "image-verification": "not_ready"}


def test_gateway_readiness_only_checks_enabled_pipelines(monkeypatch):
    monkeypatch.setenv("GATEWAY_ENABLED_PIPELINES", "ocr-custom")
    monkeypatch.delenv("GATEWAY_REQUIRED_PIPELINES", raising=False)
    checked = []

    def probe(base_url: str, *, request_id: str, timeout: float) -> None:
        checked.append(base_url)

    monkeypatch.setattr(gateway, "get_readiness", probe)
    response = client.get("/api/v1/readiness")

    assert response.status_code == 200
    assert response.json()["data"]["status"] == "ready"
    assert checked == [gateway.OCR_CUSTOM_URL]


def test_gateway_readiness_fails_when_a_required_pipeline_is_down(monkeypatch):
    monkeypatch.setenv("GATEWAY_ENABLED_PIPELINES", "ocr-custom,image-verification")
    monkeypatch.setenv("GATEWAY_REQUIRED_PIPELINES", "image-verification")

    def probe(base_url: str, *, request_id: str, timeout: float) -> None:
        if base_url == gateway.IMAGE_VERIFICATION_URL:
            _not_ready(base_url, request_id=request_id, timeout=timeout)

    monkeypatch.setattr(gateway, "get_readiness", probe)
    response = client.get("/api/v1/readiness")

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "REQUIRED_UPSTREAMS_NOT_READY"
    assert error["details"][0]["summary"]["required_not_ready"] == ["image-verification"]


def test_gateway_readiness_fails_when_every_enabled_pipeline_is_down(monkeypatch):
    monkeypatch.setenv("GATEWAY_ENABLED_PIPELINES", "ocr-custom,image-verification")
    monkeypatch.delenv("GATEWAY_REQUIRED_PIPELINES", raising=False)
    monkeypatch.setattr(gateway, "get_readiness", _not_ready)

    response = client.get("/api/v1/readiness")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "NO_UPSTREAMS_READY"
