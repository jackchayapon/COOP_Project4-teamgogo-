import json
import logging
import os
import socket
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import cv2
import numpy as np


logger = logging.getLogger(__name__)


class ModelRuntimeUnavailableError(RuntimeError):
    pass


def _gateway_url() -> Optional[str]:
    if os.getenv("MODEL_RUNTIME_ROLE", "").strip().lower() == "service":
        return None
    value = os.getenv("MODEL_GATEWAY_URL", "").strip().rstrip("/")
    return value or None


def is_model_runtime_configured() -> bool:
    return bool(_gateway_url())


def model_runtime_configuration_error() -> str:
    return "MODEL_GATEWAY_URL is not configured."


def _image_to_png_bytes(image: np.ndarray) -> bytes:
    if image is None or image.size == 0:
        raise ValueError("Invalid image for model runtime request.")
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Unable to encode image for model runtime request.")
    return encoded.tobytes()


def _path_to_image_bytes(image_path: str) -> tuple[bytes, str, str]:
    path = Path(image_path)
    if not path.exists():
        raise ValueError(f"Model runtime input image not found: {image_path}")
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in {"jpg", "jpeg"} else f"image/{suffix}"
    return path.read_bytes(), path.name or f"upload.{suffix}", mime


def _multipart_body(
    image_bytes: bytes,
    filename: str = "image.png",
    content_type: str = "image/png",
    fields: Optional[Dict[str, str]] = None,
) -> tuple[bytes, str]:
    boundary = f"----mint-gateway-{uuid.uuid4().hex}"
    chunks: List[bytes] = []
    for name, value in (fields or {}).items():
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("ascii"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii"),
                str(value).encode("utf-8"),
                b"\r\n",
            ]
        )
    chunks.extend(
        [
            f"--{boundary}\r\n".encode("ascii"),
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'.encode("ascii"),
            f"Content-Type: {content_type}\r\n\r\n".encode("ascii"),
            image_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("ascii"),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _safe_netloc(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc or parsed.path


def _format_gateway_error(service: str, status: int, body: str) -> str:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return f"Gateway {service} HTTP {status}: {body}"
    if not isinstance(parsed, dict):
        return f"Gateway {service} HTTP {status}: {body}"
    error = parsed.get("error")
    if not isinstance(error, dict):
        return f"Gateway {service} HTTP {status}: {body}"
    code = str(error.get("code") or "GATEWAY_ERROR")
    message = str(error.get("message") or "Gateway request failed.")
    request_id = str(error.get("request_id") or "")
    suffix = f" (request_id={request_id})" if request_id else ""
    return f"Gateway {service} {code}: {message}{suffix}"


def _gateway_post_image(
    service: str,
    endpoint: str,
    image_bytes: bytes,
    *,
    filename: str = "image.png",
    content_type: str = "image/png",
    fields: Optional[Dict[str, Any]] = None,
    query: Optional[Dict[str, str]] = None,
    timeout: float = 240.0,
) -> Dict[str, Any]:
    base_url = _gateway_url()
    if not base_url:
        raise ModelRuntimeUnavailableError(model_runtime_configuration_error())

    started = time.perf_counter()
    body, body_content_type = _multipart_body(
        image_bytes,
        filename=filename,
        content_type=content_type,
        fields={
            key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
            for key, value in (fields or {}).items()
        },
    )
    query_string = f"?{urllib.parse.urlencode(query)}" if query else ""
    url = f"{base_url}{endpoint}{query_string}"
    current_request_id = f"mint_{uuid.uuid4().hex}"
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": body_content_type, "X-Request-ID": current_request_id},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            status = response.status
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        logger.info(
            "Gateway model call: service=%s url=%s status=%s request_id=%s elapsed=%.3fs",
            service,
            _safe_netloc(base_url),
            error.code,
            current_request_id,
            time.perf_counter() - started,
        )
        raise ModelRuntimeUnavailableError(_format_gateway_error(service, error.code, detail)) from error
    except (TimeoutError, socket.timeout) as error:
        logger.info(
            "Gateway model call: service=%s url=%s timeout=%s request_id=%s elapsed=%.3fs",
            service,
            _safe_netloc(base_url),
            timeout,
            current_request_id,
            time.perf_counter() - started,
        )
        raise ModelRuntimeUnavailableError(f"Gateway {service} timed out after {timeout} seconds.") from error
    except OSError as error:
        logger.info(
            "Gateway model call: service=%s url=%s error=%s request_id=%s elapsed=%.3fs",
            service,
            _safe_netloc(base_url),
            error,
            current_request_id,
            time.perf_counter() - started,
        )
        raise ModelRuntimeUnavailableError(f"Gateway {service} unavailable: {error}") from error

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ModelRuntimeUnavailableError(f"Gateway {service} returned invalid JSON.") from error
    if not isinstance(parsed, dict):
        raise ModelRuntimeUnavailableError(f"Gateway {service} returned an invalid response.")
    if "error" in parsed:
        raise ModelRuntimeUnavailableError(_format_gateway_error(service, status, raw))
    if "data" not in parsed:
        raise ModelRuntimeUnavailableError(f"Gateway {service} response missing data.")
    data = parsed.get("data")
    if not isinstance(data, dict):
        raise ModelRuntimeUnavailableError(f"Gateway {service} response data must be an object.")
    meta = parsed.get("meta") if isinstance(parsed.get("meta"), dict) else {}
    logger.info(
        "Gateway model call: service=%s url=%s status=%s request_id=%s gateway_request_id=%s elapsed=%.3fs",
        service,
        _safe_netloc(base_url),
        status,
        current_request_id,
        meta.get("request_id"),
        time.perf_counter() - started,
    )
    return data


def _log_normalized(service: str) -> None:
    logger.info("Gateway model normalization: service=%s success=true", service)


def _as_float(value: Any, fallback: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if not np.isfinite(parsed):
        return fallback
    return parsed


def _polygon_to_bbox(points: Any, image_width: int, image_height: int) -> Optional[Dict[str, float]]:
    try:
        array = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.ndim == 1 and array.size >= 4:
        left, top, right, bottom = array[:4]
    elif array.ndim >= 2 and array.shape[-1] >= 2:
        flat = array.reshape(-1, array.shape[-1])
        xs = flat[:, 0]
        ys = flat[:, 1]
        left, top, right, bottom = float(np.min(xs)), float(np.min(ys)), float(np.max(xs)), float(np.max(ys))
    else:
        return None
    left = max(0.0, min(float(image_width), float(left)))
    top = max(0.0, min(float(image_height), float(top)))
    right = max(0.0, min(float(image_width), float(right)))
    bottom = max(0.0, min(float(image_height), float(bottom)))
    width = max(0.0, right - left)
    height = max(0.0, bottom - top)
    if width <= 0 or height <= 0:
        return None
    return {"x": left, "y": top, "width": width, "height": height}


def _bbox_to_roi(bbox: Dict[str, float], image_width: int, image_height: int) -> Dict[str, float]:
    safe_width = max(1, image_width)
    safe_height = max(1, image_height)
    return {
        "x_ratio": bbox["x"] / safe_width,
        "y_ratio": bbox["y"] / safe_height,
        "width_ratio": bbox["width"] / safe_width,
        "height_ratio": bbox["height"] / safe_height,
    }


def _normalize_region_type(value: Any, fallback: str = "text") -> str:
    label = str(value or fallback).strip().lower()
    if "table" in label and "title" not in label and "caption" not in label:
        return "table"
    if any(token in label for token in ("image", "figure", "pic", "seal", "logo", "chart")):
        return "image"
    return "text"


def _region_from_gateway(region: Dict[str, Any], image_width: int, image_height: int) -> Optional[Dict[str, Any]]:
    bbox_value = region.get("bbox")
    bbox: Optional[Dict[str, float]] = None
    if isinstance(bbox_value, dict):
        try:
            bbox = {
                "x": float(bbox_value.get("x") or 0.0),
                "y": float(bbox_value.get("y") or 0.0),
                "width": float(bbox_value.get("width") or 0.0),
                "height": float(bbox_value.get("height") or 0.0),
            }
        except (TypeError, ValueError):
            bbox = None
    elif isinstance(bbox_value, list) and len(bbox_value) >= 4:
        try:
            left, top, right, bottom = [float(value) for value in bbox_value[:4]]
            bbox = {
                "x": left,
                "y": top,
                "width": max(0.0, right - left),
                "height": max(0.0, bottom - top),
            }
        except (TypeError, ValueError):
            bbox = None
    elif isinstance(region.get("bbox_ratio"), list) and len(region["bbox_ratio"]) >= 4:
        try:
            left, top, right, bottom = [float(value) for value in region["bbox_ratio"][:4]]
            bbox = {
                "x": left * image_width,
                "y": top * image_height,
                "width": max(0.0, (right - left) * image_width),
                "height": max(0.0, (bottom - top) * image_height),
            }
        except (TypeError, ValueError):
            bbox = None
    if not bbox or bbox["width"] <= 0 or bbox["height"] <= 0:
        return None
    confidence = _as_float(region.get("confidence", region.get("score")), 0.0)
    region_type = _normalize_region_type(region.get("type") or region.get("data_type") or region.get("label"), "text")
    return {
        "type": region_type,
        "data_type": region_type,
        "bbox": bbox,
        "roi": _bbox_to_roi(bbox, image_width, image_height),
        "confidence": confidence,
        "score": confidence,
        "source": region.get("source") or "gateway",
        "label": region.get("label") or region_type,
    }


def _normalize_gateway_layout(raw: Dict[str, Any], image: np.ndarray) -> Dict[str, Any]:
    height, width = image.shape[:2]
    image_info = raw.get("image") if isinstance(raw.get("image"), dict) else {}
    image_width = int(image_info.get("width") or raw.get("image_width") or width)
    image_height = int(image_info.get("height") or raw.get("image_height") or height)
    regions = [
        normalized
        for region in raw.get("regions", [])
        if isinstance(region, dict)
        for normalized in [_region_from_gateway(region, image_width, image_height)]
        if normalized is not None
    ]
    regions.sort(key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))
    return {
        "engine": "gateway_layout",
        "model": str(raw.get("model") or "Gateway layout pipeline"),
        "image_width": image_width,
        "image_height": image_height,
        "regions": regions,
        "raw_predictions": raw.get("raw", raw.get("regions", [])),
    }


def _segments_from_gateway_ocr(raw: Dict[str, Any], image_width: int = 1, image_height: int = 1) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    lines = raw.get("lines")
    if isinstance(lines, list):
        for line in lines:
            if not isinstance(line, dict):
                continue
            text = str(line.get("text") or "")
            confidence = _as_float(line.get("rec_score", line.get("confidence")), 0.0)
            segment: Dict[str, Any] = {"text": text, "confidence": confidence}
            bbox = _polygon_to_bbox(line.get("polygon"), image_width, image_height)
            if bbox:
                segment["bbox"] = bbox
                segment["roi"] = _bbox_to_roi(bbox, image_width, image_height)
            if "det_score" in line:
                segment["det_score"] = line.get("det_score")
            segments.append(segment)
        return segments
    predictions = raw.get("predictions")
    if isinstance(predictions, list):
        for prediction in predictions:
            if not isinstance(prediction, dict):
                continue
            texts = prediction.get("rec_texts") or prediction.get("texts") or prediction.get("text") or prediction.get("rec_text")
            scores = prediction.get("rec_scores") or prediction.get("scores") or prediction.get("confidence") or prediction.get("score") or prediction.get("rec_score")
            if isinstance(texts, list):
                for index, text in enumerate(texts):
                    score = scores[index] if isinstance(scores, list) and index < len(scores) else scores
                    segments.append({"text": str(text or ""), "confidence": _as_float(score, 0.0)})
            elif texts is not None:
                segments.append({"text": str(texts or ""), "confidence": _as_float(scores, 0.0)})
    return segments


def _normalize_gateway_ocr(raw: Dict[str, Any], *, image_width: int = 1, image_height: int = 1) -> Dict[str, Any]:
    segments = _segments_from_gateway_ocr(raw, image_width=image_width, image_height=image_height)
    text = "\n".join(segment["text"] for segment in segments if segment.get("text"))
    confidences = [float(segment.get("confidence") or 0.0) for segment in segments if segment.get("text")]
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return {
        "text": text,
        "confidence": float(confidence),
        "segments": segments,
        "raw_segments": segments,
        "preprocessing": "gateway_ocr",
        "engine": str(raw.get("engine") or "gateway_ocr"),
        "model": str(raw.get("model") or raw.get("rec_model") or "Gateway OCR pipeline"),
        "raw_predictions": raw.get("predictions", raw.get("lines", [])),
    }


def _normalize_gateway_document_ocr(raw: Dict[str, Any], image_path: str) -> Dict[str, Any]:
    image = cv2.imread(image_path)
    if image is None or image.size == 0:
        raise ModelRuntimeUnavailableError("Unable to decode image for Gateway OCR normalization.")
    height, width = image.shape[:2]
    result = _normalize_gateway_ocr(raw, image_width=width, image_height=height)
    regions: List[Dict[str, Any]] = []
    for index, segment in enumerate(result["segments"], start=1):
        bbox = segment.get("bbox")
        if not isinstance(bbox, dict):
            continue
        regions.append(
            {
                "index": index,
                "text": segment.get("text") or "",
                "confidence": float(segment.get("confidence") or 0.0),
                "bbox": bbox,
                "roi": _bbox_to_roi(bbox, width, height),
                "raw_segment": segment,
            }
        )
    return {
        **result,
        "image_width": width,
        "image_height": height,
        "regions": regions,
    }


def _first_gateway_table_prediction(raw: Dict[str, Any]) -> Dict[str, Any]:
    structure = raw.get("structure") if isinstance(raw.get("structure"), dict) else {}
    predictions = structure.get("predictions")
    if not isinstance(predictions, list):
        return {}
    for prediction in predictions:
        if isinstance(prediction, dict):
            return prediction
    return {}


def _html_from_table_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, (str, int, float)) for item in value):
        joined = "".join(str(item) for item in value)
        return joined if "<" in joined and ">" in joined else ""
    if isinstance(value, dict):
        for key in ("table_html", "html", "pred_html", "structure"):
            html = _html_from_table_value(value.get(key))
            if html:
                return html
    return ""


def _rows_from_table_value(value: Any) -> List[Any]:
    if not isinstance(value, dict):
        return []
    for key in ("table_rows", "rows"):
        rows = value.get(key)
        if isinstance(rows, list):
            return rows
    return []


def _structured_from_table_value(value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    for key in ("table_structured", "structured"):
        structured = value.get(key)
        if isinstance(structured, dict):
            return structured
    rows = value.get("rows")
    cells = value.get("cells")
    if isinstance(rows, list) or isinstance(cells, list):
        structured: Dict[str, Any] = {}
        if isinstance(rows, list):
            structured["rows"] = rows
        if isinstance(cells, list):
            structured["cells"] = cells
        return structured
    return None


def _normalize_gateway_table(raw: Dict[str, Any]) -> Dict[str, Any]:
    structure = raw.get("structure") if isinstance(raw.get("structure"), dict) else {}
    prediction = _first_gateway_table_prediction(raw)
    prediction_structure = prediction.get("structure") if isinstance(prediction.get("structure"), (dict, list, str)) else None
    table_html = raw.get("table_html") if isinstance(raw.get("table_html"), str) else ""
    table_rows = raw.get("table_rows") if isinstance(raw.get("table_rows"), list) else []
    structured = raw.get("table_structured") if isinstance(raw.get("table_structured"), dict) else None
    if not table_html:
        table_html = _html_from_table_value(structure) or _html_from_table_value(prediction) or _html_from_table_value(prediction_structure)
    if not table_rows:
        table_rows = _rows_from_table_value(structure) or _rows_from_table_value(prediction) or _rows_from_table_value(prediction_structure)
    if structured is None:
        structured = _structured_from_table_value(structure) or _structured_from_table_value(prediction) or _structured_from_table_value(prediction_structure)
    ocr = raw.get("ocr") if isinstance(raw.get("ocr"), dict) else {}
    return {
        "text": str(ocr.get("text") or ""),
        "confidence": _as_float(raw.get("quality_score", ocr.get("confidence")), 0.0),
        "segments": ocr.get("segments") if isinstance(ocr.get("segments"), list) else [],
        "attempts": [],
        "preprocessing": "gateway_table_recognition",
        "engine": "table_recognition_v2",
        "model": str(raw.get("selected_method") or raw.get("table_mode") or "Gateway table pipeline"),
        "table_html": table_html,
        "table_rows": table_rows,
        "table_structured": structured,
        "table_debug": {"gateway_raw": raw, "remote_runtime_called": True},
    }


def _normalize_gateway_siglip(raw: Dict[str, Any]) -> Dict[str, Any]:
    rankings = raw.get("rankings") if isinstance(raw.get("rankings"), list) else []
    total = sum(max(0.0, _as_float(item.get("score") if isinstance(item, dict) else None, 0.0)) for item in rankings) or 1.0
    labels = []
    for index, item in enumerate(rankings, start=1):
        if not isinstance(item, dict):
            continue
        score = _as_float(item.get("score"), 0.0)
        labels.append(
            {
                "image_category": str(item.get("value") or ""),
                "label": str(item.get("label") or item.get("value") or ""),
                "prompt": str(item.get("prompt") or ""),
                "score": round(score, 4),
                "rank": index,
            }
        )
    score = _as_float(raw.get("score"), 0.0)
    return {
        "score": round(score, 4),
        "evidence_score": round(_as_float(raw.get("evidence_score"), score), 4),
        "passed": bool(raw.get("passed")),
        "status": str(raw.get("status") or ("matched" if raw.get("passed") else "mismatched")),
        "failure_reason": str(raw.get("failure_reason") or ("passed" if raw.get("passed") else "rank_score_or_margin_threshold_failed")),
        "image_category": str(raw.get("image_category") or ""),
        "image_category_label": str(raw.get("image_category_label") or raw.get("image_category") or ""),
        "prompt": str(raw.get("prompt") or ""),
        "predicted_category": str(raw.get("predicted_category") or ""),
        "predicted_label": str(raw.get("predicted_label") or ""),
        "predicted_prompt": str(raw.get("predicted_prompt") or ""),
        "target_rank": int(raw.get("target_rank") or 0),
        "score_margin": round(_as_float(raw.get("score_margin"), 0.0), 4),
        "raw_logit": score,
        "raw_pair_score": score,
        "relative_percentage": round((max(0.0, score) / total) * 100.0, 2),
        "verification_threshold": round(_as_float(raw.get("verification_threshold"), 0.0), 4),
        "margin_threshold": round(_as_float(raw.get("margin_threshold"), 0.0), 4),
        "model_name": "gateway_siglip",
        "model_version": "gateway_siglip",
        "scoring_version": "siglip-image-category-binary-v3",
        "version": "siglip-image-category-binary-v3",
        "device": "remote",
        "labels": labels,
        "ui_percentages": [{"image_category": item["image_category"], "percentage": round((max(0.0, float(item["score"])) / total) * 100.0, 2)} for item in labels],
        "error": None,
    }


def remote_analyze_layout(image: np.ndarray, expand_text_rois: bool = False, auto_roi_mode: str = "text_line") -> Optional[Dict[str, Any]]:
    raw = _gateway_post_image(
        "layout",
        "/api/v1/document-layouts",
        _image_to_png_bytes(image),
        fields={"expand_text_rois": expand_text_rois, "auto_roi_mode": auto_roi_mode.replace("_", "-")},
    )
    result = _normalize_gateway_layout(raw, image)
    _log_normalized("layout")
    return result


def remote_detect_text_boxes(image_path: str) -> Optional[Dict[str, Any]]:
    image_bytes, filename, content_type = _path_to_image_bytes(image_path)
    image = cv2.imread(image_path)
    if image is None or image.size == 0:
        raise ModelRuntimeUnavailableError("Unable to decode image for Gateway text detection normalization.")
    raw = _gateway_post_image(
        "text-detection",
        "/api/v1/document-layouts",
        image_bytes,
        filename=filename,
        content_type=content_type,
        fields={"expand_text_rois": False, "auto_roi_mode": "text-line"},
    )
    result = _normalize_gateway_layout(raw, image)
    result["engine"] = "gateway_text_detection"
    _log_normalized("text-detection")
    return result


def remote_recognize_image(image: np.ndarray) -> Optional[Dict[str, Any]]:
    raw = _gateway_post_image(
        "ocr",
        "/api/v1/ocr-results",
        _image_to_png_bytes(image),
        query={"engine": "custom"},
    )
    result = _normalize_gateway_ocr(raw, image_width=int(image.shape[1]), image_height=int(image.shape[0]))
    _log_normalized("ocr")
    return result


def remote_recognize_images(images: List[np.ndarray]) -> Optional[Dict[str, Any]]:
    return {"results": [remote_recognize_image(image) or {} for image in images]}


def remote_recognize_document(image_path: str) -> Optional[Dict[str, Any]]:
    image_bytes, filename, content_type = _path_to_image_bytes(image_path)
    raw = _gateway_post_image(
        "ocr",
        "/api/v1/ocr-results",
        image_bytes,
        filename=filename,
        content_type=content_type,
        query={"engine": "custom"},
        timeout=240.0,
    )
    result = _normalize_gateway_document_ocr(raw, image_path)
    _log_normalized("document-ocr")
    return result


def remote_recognize_table(image: np.ndarray) -> Optional[Dict[str, Any]]:
    raw = _gateway_post_image("table", "/api/v1/table-results", _image_to_png_bytes(image), timeout=240.0)
    result = _normalize_gateway_table(raw)
    _log_normalized("table")
    return result


def remote_verify_image_category(
    image_path: str,
    image_category: str,
    categories: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    image_bytes, filename, content_type = _path_to_image_bytes(image_path)
    raw = _gateway_post_image(
        "image-verification",
        "/api/v1/image-verifications",
        image_bytes,
        filename=filename,
        content_type=content_type,
        fields={"image_category": image_category, "categories": categories or []},
        timeout=240.0,
    )
    result = _normalize_gateway_siglip(raw)
    _log_normalized("siglip")
    return result
