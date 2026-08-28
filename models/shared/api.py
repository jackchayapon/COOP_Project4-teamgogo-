from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from shared.contracts import API_VERSION, ModelAPIError, request_id, success_response
from shared.rate_limit import InMemoryRateLimiter, client_key, rate_limit_headers


logger = logging.getLogger("model_api")
_HEALTH_PATHS = {"/health", f"/api/{API_VERSION}/health", f"/api/{API_VERSION}/readiness"}

IMAGE_REQUEST_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "image": {"type": "string", "format": "binary"},
                        "image_base64": {"type": "string", "description": "Optional Data URL/Base64 alternative"},
                    },
                }
            },
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["image"],
                    "properties": {"image": {"type": "string", "description": "Base64 or Data URL"}},
                    "additionalProperties": True,
                }
            },
        },
    }
}

BATCH_IMAGE_REQUEST_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "images": {"type": "array", "items": {"type": "string", "format": "binary"}},
                    },
                }
            },
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["images"],
                    "properties": {"images": {"type": "array", "items": {"type": "string"}}},
                }
            },
        },
    }
}


@dataclass
class ImageRequest:
    paths: list[Path]
    fields: dict[str, Any]

    @property
    def path(self) -> Path:
        return self.paths[0]

    def cleanup(self) -> None:
        for path in self.paths:
            path.unlink(missing_ok=True)


def _docs_url(request: Request, code: str) -> str:
    configured = os.getenv("ERROR_DOCS_URL", "").strip()
    if configured:
        return f"{configured.rstrip('/')}#{code.lower()}"
    return f"{str(request.base_url).rstrip('/')}/docs"


def _error_body(
    request: Request,
    *,
    code: str,
    message: str,
    details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details or [],
            "request_id": request_id(request),
            "docs": _docs_url(request, code),
        }
    }


def _safe_received(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value if not isinstance(value, str) else value[:200]
    if isinstance(value, list):
        return [_safe_received(item) for item in value[:10]]
    if isinstance(value, dict):
        return {str(key): _safe_received(item) for key, item in list(value.items())[:10]}
    return str(value)[:200]


def create_app(title: str, model_name: str, *, service_name: str | None = None) -> FastAPI:
    service = service_name or title.lower().replace(" ", "-")
    app = FastAPI(title=title, version="1.0.0")
    app.state.service_name = service
    app.state.model_name = model_name
    origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "").split(",") if item.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials="*" not in origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
            expose_headers=["X-Request-ID", "X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset", "Retry-After"],
        )
    limiter = InMemoryRateLimiter()

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[..., Any]):
        supplied = request.headers.get("x-request-id", "").strip()
        valid_supplied = bool(
            supplied
            and len(supplied) <= 128
            and supplied.replace("-", "").replace("_", "").isalnum()
        )
        request.state.request_id = supplied if valid_supplied else f"req_{uuid.uuid4().hex}"
        request.state.started_at = time.perf_counter()

        decision = None
        if request.url.path not in _HEALTH_PATHS:
            decision = limiter.check(client_key(request))
            if not decision.allowed:
                headers = rate_limit_headers(decision)
                headers["Retry-After"] = str(decision.reset_after)
                headers["X-Request-ID"] = request.state.request_id
                return JSONResponse(
                    status_code=429,
                    content=_error_body(
                        request,
                        code="RATE_LIMIT_EXCEEDED",
                        message="Too many requests. Retry after the indicated interval.",
                        details=[{"retry_after_seconds": decision.reset_after}],
                    ),
                    headers=headers,
                )

        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        if decision is not None:
            for key, value in rate_limit_headers(decision).items():
                response.headers[key] = value
        elapsed = round((time.perf_counter() - request.state.started_at) * 1000, 2)
        response.headers["Server-Timing"] = f"app;dur={elapsed}"
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%s",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed,
        )
        return response

    @app.exception_handler(ModelAPIError)
    async def model_api_error_handler(request: Request, exc: ModelAPIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(
                request,
                code=exc.code,
                message=exc.message,
                details=exc.details,
            ),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {
                "field": ".".join(str(part) for part in error.get("loc", []) if part not in {"body", "query"}),
                "issue": error.get("msg", "Invalid value"),
                "type": error.get("type", "validation_error"),
                "received": _safe_received(error.get("input")),
            }
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=_error_body(
                request,
                code="VALIDATION_ERROR",
                message="The request did not pass validation.",
                details=details,
            ),
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        code_by_status = {
            400: "BAD_REQUEST",
            404: "RESOURCE_NOT_FOUND",
            405: "METHOD_NOT_ALLOWED",
            413: "PAYLOAD_TOO_LARGE",
            415: "UNSUPPORTED_MEDIA_TYPE",
            422: "VALIDATION_ERROR",
            503: "SERVICE_UNAVAILABLE",
        }
        detail = exc.detail
        details = detail if isinstance(detail, list) else []
        message = detail if isinstance(detail, str) else "The request could not be processed."
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(
                request,
                code=code_by_status.get(exc.status_code, "HTTP_ERROR"),
                message=message,
                details=details,
            ),
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error request_id=%s", request_id(request), exc_info=exc)
        details: list[dict[str, Any]] = []
        if os.getenv("DEBUG_ERRORS", "false").strip().lower() in {"1", "true", "yes", "on"}:
            details.append({"exception_type": type(exc).__name__, "reason": str(exc)[:500]})
        return JSONResponse(
            status_code=500,
            content=_error_body(
                request,
                code="INTERNAL_ERROR",
                message="An unexpected error occurred. Use request_id to inspect server logs.",
                details=details,
            ),
        )

    @app.get(f"/api/{API_VERSION}/health", tags=["Operations"])
    def health(request: Request) -> dict[str, Any]:
        return success_response(
            request,
            {
                "status": "ok",
                "model": model_name,
                "device": os.getenv("MODEL_DEVICE", "gpu:0"),
            },
            service=service,
            model=model_name,
        )

    @app.get("/health", include_in_schema=False)
    def legacy_health(request: Request) -> dict[str, Any]:
        return health(request)

    return app


def add_readiness_route(app: FastAPI, loader: Callable[[], Any]) -> None:
    service = str(app.state.service_name)
    model_name = str(app.state.model_name)

    @app.get(f"/api/{API_VERSION}/readiness", tags=["Operations"])
    def readiness(request: Request) -> dict[str, Any]:
        try:
            loader()
        except Exception as exc:
            logger.exception("Model readiness failed request_id=%s", request_id(request), exc_info=exc)
            raise ModelAPIError(
                503,
                "MODEL_NOT_READY",
                "The model could not be loaded.",
                details=[{"model": model_name, "reason": str(exc)[:500]}],
            ) from exc
        return success_response(
            request,
            {"status": "ready"},
            service=service,
            model=model_name,
        )


def _max_upload_bytes() -> int:
    return max(1, int(os.getenv("MAX_UPLOAD_MB", "20"))) * 1024 * 1024


def _decode_base64(value: str) -> bytes:
    encoded = value.split(",", 1)[1] if "," in value else value
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ModelAPIError(
            422,
            "INVALID_IMAGE_BASE64",
            "The image field is not valid Base64.",
            details=[{"field": "image", "issue": "invalid_base64"}],
        ) from exc


def _write_verified_image(data: bytes) -> Path:
    if not data:
        raise ModelAPIError(422, "EMPTY_IMAGE", "The uploaded image is empty.")
    if len(data) > _max_upload_bytes():
        raise ModelAPIError(
            413,
            "PAYLOAD_TOO_LARGE",
            f"Image exceeds the {int(os.getenv('MAX_UPLOAD_MB', '20'))} MB limit.",
            details=[{"received_bytes": len(data), "max_bytes": _max_upload_bytes()}],
        )
    try:
        with Image.open(io.BytesIO(data)) as source:
            source.verify()
            image_format = (source.format or "PNG").lower()
    except (UnidentifiedImageError, OSError) as exc:
        raise ModelAPIError(
            422,
            "INVALID_IMAGE",
            "The uploaded content is not a readable image.",
            details=[{"field": "image", "issue": "decode_failed"}],
        ) from exc
    suffix = ".jpg" if image_format in {"jpg", "jpeg"} else f".{image_format}"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(data)
        return Path(handle.name)


async def parse_image_request(request: Request, *, multiple: bool = False) -> ImageRequest:
    """Accept image input as multipart upload or JSON Base64/Data URL."""
    content_type = request.headers.get("content-type", "").lower()
    fields: dict[str, Any] = {}
    raw_images: list[bytes] = []

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        for key, value in form.multi_items():
            if hasattr(value, "read"):
                if key in {"image", "images"}:
                    raw_images.append(await value.read())
                continue
            if key in fields:
                existing = fields[key]
                fields[key] = [existing, value] if not isinstance(existing, list) else [*existing, value]
            else:
                fields[key] = value
        base64_value = fields.pop("image_base64", None)
        if base64_value and not raw_images:
            values = base64_value if isinstance(base64_value, list) else [base64_value]
            raw_images.extend(_decode_base64(str(value)) for value in values)
    elif content_type.startswith("application/json"):
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise ModelAPIError(400, "INVALID_JSON", "The request body is not valid JSON.") from exc
        if not isinstance(payload, dict):
            raise ModelAPIError(422, "VALIDATION_ERROR", "The JSON body must be an object.")
        values = payload.get("images") if multiple else payload.get("image", payload.get("image_base64"))
        if values is not None:
            image_values = values if isinstance(values, list) else [values]
            raw_images.extend(_decode_base64(str(value)) for value in image_values)
        fields = {key: value for key, value in payload.items() if key not in {"image", "images", "image_base64"}}
    else:
        raise ModelAPIError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Use multipart/form-data or application/json with a Base64 image.",
            details=[{"received": content_type or "missing"}],
        )

    if not raw_images:
        field_name = "images" if multiple else "image"
        raise ModelAPIError(
            422,
            "IMAGE_REQUIRED",
            f"The {field_name} field is required.",
            details=[{"field": field_name, "issue": "required"}],
        )
    if not multiple and len(raw_images) != 1:
        raise ModelAPIError(422, "TOO_MANY_IMAGES", "This endpoint accepts exactly one image.")
    paths: list[Path] = []
    try:
        paths = [_write_verified_image(data) for data in raw_images]
        return ImageRequest(paths=paths, fields=fields)
    except Exception:
        for path in paths:
            path.unlink(missing_ok=True)
        raise


def parse_bool(value: Any, *, field: str, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ModelAPIError(
        422,
        "VALIDATION_ERROR",
        f"{field} must be a boolean.",
        details=[{"field": field, "issue": "boolean_required", "received": _safe_received(value)}],
    )


def parse_float(
    value: Any,
    *,
    field: str,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelAPIError(
            422,
            "VALIDATION_ERROR",
            f"{field} must be numeric.",
            details=[{"field": field, "issue": "number_required", "received": _safe_received(value)}],
        ) from exc
    if (minimum is not None and parsed < minimum) or (maximum is not None and parsed > maximum):
        raise ModelAPIError(
            422,
            "VALIDATION_ERROR",
            f"{field} is outside the allowed range.",
            details=[{"field": field, "minimum": minimum, "maximum": maximum, "received": parsed}],
        )
    return parsed


def parse_json_field(value: Any, *, field: str, default: Any = None) -> Any:
    if value is None:
        return default
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ModelAPIError(
            422,
            "VALIDATION_ERROR",
            f"{field} must contain valid JSON.",
            details=[{"field": field, "issue": "invalid_json"}],
        ) from exc


def run_image_inference(handler: Callable[[str], Any], path: Path) -> Any:
    try:
        return handler(str(path))
    except ModelAPIError:
        raise
    except FileNotFoundError as exc:
        raise ModelAPIError(
            503,
            "MODEL_WEIGHTS_UNAVAILABLE",
            "Model weights are unavailable.",
            details=[{"reason": str(exc)[:500]}],
        ) from exc
    except (RuntimeError, OSError) as exc:
        message = str(exc)
        lowered = message.lower()
        code = "GPU_UNAVAILABLE" if any(token in lowered for token in ("cuda", "gpu", "cudnn")) else "MODEL_INFERENCE_FAILED"
        status = 503 if code == "GPU_UNAVAILABLE" else 500
        raise ModelAPIError(
            status,
            code,
            "The model could not complete inference.",
            details=[{"reason": message[:500]}],
        ) from exc
    except Exception as exc:
        raise ModelAPIError(
            500,
            "MODEL_INFERENCE_FAILED",
            "The model could not complete inference.",
            details=[{"reason": str(exc)[:500]}],
        ) from exc
