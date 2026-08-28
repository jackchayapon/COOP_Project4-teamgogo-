import base64
import json
import logging
import os
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import cv2
import numpy as np


logger = logging.getLogger(__name__)


class ModelRuntimeUnavailableError(RuntimeError):
    pass


def _model_api_mode() -> str:
    mode = os.getenv("MODEL_API_MODE", "legacy").strip().lower()
    return mode if mode in {"legacy", "hut"} else "legacy"


def _runtime_url() -> Optional[str]:
    if os.getenv("MODEL_RUNTIME_ROLE", "").strip().lower() == "service":
        return None
    value = os.getenv("MODEL_SERVICE_URL", "").strip().rstrip("/")
    return value or None


def is_model_runtime_configured() -> bool:
    if os.getenv("MODEL_RUNTIME_ROLE", "").strip().lower() == "service":
        return False
    if _model_api_mode() == "hut":
        return True
    return bool(_runtime_url())


def model_runtime_configuration_error() -> str:
    if _model_api_mode() == "hut":
        return "Hut model runtime is not configured."
    return "MODEL_SERVICE_URL is not configured."


def _image_to_data_url(image: np.ndarray) -> str:
    if image is None or image.size == 0:
        raise ValueError("Invalid image for model runtime request.")
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Unable to encode image for model runtime request.")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _path_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    if not path.exists():
        raise ValueError(f"Model runtime input image not found: {image_path}")
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    return f"data:image/{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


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


def _hut_url(env_name: str, *, raise_missing: bool = True) -> Optional[str]:
    value = os.getenv(env_name, "").strip().rstrip("/")
    if value:
        return value
    if raise_missing:
        raise ModelRuntimeUnavailableError(f"{env_name} is not configured.")
    return None


def _hut_text_detection_url(*, raise_missing: bool = True) -> Optional[str]:
    version = os.getenv("HUT_TEXT_DET_VERSION", "v5").strip().lower()
    if version in {"6", "v6", "ocrv6"}:
        return _hut_url("HUT_TEXT_DET_V6_URL", raise_missing=raise_missing)
    if version in {"5", "v5", "ocrv5"}:
        return _hut_url("HUT_TEXT_DET_V5_URL", raise_missing=raise_missing)
    raise ModelRuntimeUnavailableError(f"Unsupported HUT_TEXT_DET_VERSION: {version}")


def _hut_table_url() -> str:
    variant = os.getenv("HUT_TABLE_VARIANT", "wired").strip().lower()
    if variant in {"wireless", "slanext_wireless"}:
        return _hut_url("HUT_TABLE_WIRELESS_URL") or ""
    if variant in {"wired", "slanext_wired"}:
        return _hut_url("HUT_TABLE_WIRED_URL") or ""
    raise ModelRuntimeUnavailableError(f"Unsupported HUT_TABLE_VARIANT: {variant}")


def _multipart_body(
    image_bytes: bytes,
    filename: str = "image.png",
    content_type: str = "image/png",
    fields: Optional[Dict[str, str]] = None,
) -> tuple[bytes, str]:
    boundary = f"----ocr-hut-{uuid.uuid4().hex}"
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


def _hut_post_image(
    service: str,
    url: str,
    image_bytes: bytes,
    *,
    filename: str = "image.png",
    content_type: str = "image/png",
    fields: Optional[Dict[str, str]] = None,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    started = time.perf_counter()
    body, body_content_type = _multipart_body(image_bytes, filename=filename, content_type=content_type, fields=fields)
    request = urllib.request.Request(
        f"{url}/predict",
        data=body,
        headers={"Content-Type": body_content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            status = response.status
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        logger.info("Hut model call: service=%s url=%s status=%s elapsed=%.3fs", service, _safe_netloc(url), error.code, time.perf_counter() - started)
        raise ModelRuntimeUnavailableError(f"Hut {service} HTTP {error.code}: {detail}") from error
    except OSError as error:
        logger.info("Hut model call: service=%s url=%s error=%s elapsed=%.3fs", service, _safe_netloc(url), error, time.perf_counter() - started)
        raise ModelRuntimeUnavailableError(f"Hut {service} unavailable: {error}") from error

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ModelRuntimeUnavailableError(f"Hut {service} returned invalid JSON.") from error
    if not isinstance(parsed, dict):
        raise ModelRuntimeUnavailableError(f"Hut {service} returned an invalid response.")
    logger.info("Hut model call: service=%s url=%s status=%s elapsed=%.3fs", service, _safe_netloc(url), status, time.perf_counter() - started)
    return parsed


def _log_normalized(service: str) -> None:
    logger.info("Hut model normalization: service=%s success=true", service)


def _post(endpoint: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    base_url = _runtime_url()
    if not base_url:
        raise ModelRuntimeUnavailableError("MODEL_SERVICE_URL is not configured.")

    started = time.perf_counter()
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}{endpoint}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        logger.info(
            "Model Runtime phase timing: endpoint=%s status=%s payload_bytes=%s elapsed=%.3fs",
            endpoint,
            error.code,
            len(body),
            time.perf_counter() - started,
        )
        raise ModelRuntimeUnavailableError(f"Model runtime HTTP {error.code}: {detail}") from error
    except OSError as error:
        logger.info(
            "Model Runtime phase timing: endpoint=%s error=%s payload_bytes=%s elapsed=%.3fs",
            endpoint,
            error,
            len(body),
            time.perf_counter() - started,
        )
        raise ModelRuntimeUnavailableError(f"Model runtime unavailable: {error}") from error

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ModelRuntimeUnavailableError("Model runtime returned invalid JSON.") from error

    if not parsed.get("success", True):
        raise ModelRuntimeUnavailableError(str(parsed.get("detail") or parsed.get("error") or "Model runtime request failed."))
    data = parsed.get("data")
    logger.info(
        "Model Runtime phase timing: endpoint=%s payload_bytes=%s elapsed=%.3fs",
        endpoint,
        len(body),
        time.perf_counter() - started,
    )
    return data if isinstance(data, dict) else parsed


def _value(item: Any, *keys: str) -> Any:
    if not isinstance(item, dict):
        return None
    for key in keys:
        if key in item:
            return item.get(key)
    res = item.get("res")
    if isinstance(res, dict):
        for key in keys:
            if key in res:
                return res.get(key)
    return None


def _as_float(value: Any, fallback: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    if not np.isfinite(parsed):
        return fallback
    return parsed


def _prediction_items(raw: Dict[str, Any], service: str) -> List[Any]:
    if "predictions" not in raw:
        raise ModelRuntimeUnavailableError(f"Hut {service} response missing predictions.")
    predictions = raw.get("predictions")
    if not isinstance(predictions, list):
        raise ModelRuntimeUnavailableError(f"Hut {service} response predictions must be a list.")
    return predictions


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


def _regions_from_predictions(raw: Dict[str, Any], image_width: int, image_height: int, *, service: str, default_type: str) -> List[Dict[str, Any]]:
    regions: List[Dict[str, Any]] = []
    for prediction in _prediction_items(raw, service):
        candidates = _value(prediction, "dt_polys", "polys", "boxes", "bboxes", "boxes")
        scores = _value(prediction, "dt_scores", "scores", "rec_scores")
        labels = _value(prediction, "labels", "classes", "categories")
        if candidates is None:
            candidates = [prediction]
        if isinstance(candidates, dict):
            candidates = [candidates]
        if not isinstance(candidates, list):
            continue
        for index, candidate in enumerate(candidates):
            points = candidate
            if isinstance(candidate, dict):
                points = _value(candidate, "poly", "polygon", "points", "bbox", "coordinate", "box")
            bbox = _polygon_to_bbox(points, image_width, image_height)
            if not bbox:
                continue
            score = scores[index] if isinstance(scores, list) and index < len(scores) else _value(candidate, "score", "confidence", "prob")
            label = labels[index] if isinstance(labels, list) and index < len(labels) else _value(candidate, "label", "type", "category")
            confidence = _as_float(score, 0.0)
            regions.append(
                {
                    "type": _normalize_region_type(label, default_type),
                    "bbox": bbox,
                    "roi": _bbox_to_roi(bbox, image_width, image_height),
                    "confidence": confidence,
                    "score": confidence,
                }
            )
    regions.sort(key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))
    return regions


def _normalize_hut_layout(raw: Dict[str, Any], image: np.ndarray) -> Dict[str, Any]:
    height, width = image.shape[:2]
    return {
        "engine": "hut_layout",
        "model": str(raw.get("model") or "PP-DocLayoutV3"),
        "image_width": width,
        "image_height": height,
        "regions": _regions_from_predictions(raw, width, height, service="layout", default_type="text"),
        "raw_predictions": raw.get("predictions", []),
    }


def _normalize_hut_text_detection(raw: Dict[str, Any], image_path: str) -> Dict[str, Any]:
    image = cv2.imread(image_path)
    if image is None or image.size == 0:
        raise ModelRuntimeUnavailableError("Unable to decode image for Hut text detection normalization.")
    height, width = image.shape[:2]
    return {
        "engine": "hut_text_detection",
        "model": str(raw.get("model") or "text-detection"),
        "image_width": width,
        "image_height": height,
        "regions": _regions_from_predictions(raw, width, height, service="text-detection", default_type="text"),
        "raw_predictions": raw.get("predictions", []),
    }


def _normalize_hut_recognition(raw: Dict[str, Any]) -> Dict[str, Any]:
    predictions = _prediction_items(raw, "text-recognition")
    segments: List[Dict[str, Any]] = []
    for prediction in predictions:
        texts = _value(prediction, "rec_texts", "texts", "text", "rec_text")
        scores = _value(prediction, "rec_scores", "scores", "confidence", "score", "rec_score")
        if isinstance(texts, list):
            for index, text in enumerate(texts):
                score = scores[index] if isinstance(scores, list) and index < len(scores) else scores
                segments.append({"text": str(text or ""), "confidence": _as_float(score, 0.0)})
        elif texts is not None:
            segments.append({"text": str(texts or ""), "confidence": _as_float(scores, 0.0)})
    text = "\n".join(segment["text"] for segment in segments if segment["text"])
    confidence = sum(segment["confidence"] for segment in segments) / len(segments) if segments else 0.0
    return {
        "text": text,
        "confidence": float(confidence),
        "segments": segments,
        "raw_segments": segments,
        "preprocessing": "hut_text_recognition",
        "engine": "paddle_thai_ocr",
        "model": str(raw.get("model") or "th_PP-OCRv5_mobile_rec"),
        "raw_predictions": predictions,
    }


def _normalize_hut_table(raw: Dict[str, Any]) -> Dict[str, Any]:
    predictions = _prediction_items(raw, "table")
    first = predictions[0] if predictions and isinstance(predictions[0], dict) else {}
    html = _value(first, "html", "table_html", "structure")
    rows = _value(first, "table_rows", "rows")
    structured = _value(first, "table_structured", "structured")
    return {
        "text": "",
        "confidence": _as_float(_value(first, "score", "confidence"), 0.0),
        "segments": [],
        "attempts": [],
        "preprocessing": "hut_table_recognition",
        "engine": "table_recognition_v2",
        "model": str(raw.get("model") or os.getenv("HUT_TABLE_VARIANT", "wired")),
        "table_html": html if isinstance(html, str) else "",
        "table_rows": rows if isinstance(rows, list) else [],
        "table_structured": structured if isinstance(structured, dict) else None,
        "table_debug": {"hut_raw_predictions": predictions, "remote_runtime_called": True},
    }


def _normalize_hut_siglip(
    raw: Dict[str, Any],
    image_category: str,
    categories: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    predictions = _prediction_items(raw, "siglip")
    active = [item for item in categories or [] if isinstance(item, dict) and item.get("enabled", True) and item.get("value") != "other"]
    target = next((item for item in active if str(item.get("value") or "") == image_category), None)
    prompt_to_category = {str(item.get("prompt") or item.get("label") or item.get("value")): item for item in active}
    label_rows: List[Dict[str, Any]] = []
    for item in predictions:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "")
        score = _as_float(item.get("score"), 0.0)
        category = prompt_to_category.get(label)
        value = str((category or {}).get("value") or label)
        label_rows.append(
            {
                "image_category": value,
                "label": str((category or {}).get("label") or label),
                "prompt": label,
                "score": round(score, 4),
            }
        )
    label_rows.sort(key=lambda item: item["score"], reverse=True)
    for index, item in enumerate(label_rows, start=1):
        item["rank"] = index
    target_row = next((item for item in label_rows if item["image_category"] == image_category), None)
    best = label_rows[0] if label_rows else None
    target_score = float(target_row["score"]) if target_row else 0.0
    next_best_score = max((float(item["score"]) for item in label_rows if item is not target_row), default=0.0)
    margin = target_score - next_best_score
    threshold = _as_float((target or {}).get("match_threshold"), 0.70)
    margin_threshold = _as_float((target or {}).get("margin_threshold"), 0.05)
    passed = bool(target_row and best and best["image_category"] == image_category and target_score >= threshold and margin >= margin_threshold)
    total = sum(max(0.0, float(item["score"])) for item in label_rows) or 1.0
    return {
        "score": round(target_score, 4),
        "evidence_score": round(target_score, 4),
        "passed": passed,
        "status": "matched" if passed else "mismatched",
        "failure_reason": "passed" if passed else "predicted_category_mismatch",
        "image_category": image_category,
        "image_category_label": str((target or {}).get("label") or image_category),
        "prompt": str((target or {}).get("prompt") or ""),
        "predicted_category": str((best or {}).get("image_category") or ""),
        "predicted_label": str((best or {}).get("label") or ""),
        "predicted_prompt": str((best or {}).get("prompt") or ""),
        "target_rank": int((target_row or {}).get("rank") or 0),
        "score_margin": round(margin, 4),
        "raw_logit": target_score,
        "raw_pair_score": target_score,
        "relative_percentage": round((target_score / total) * 100.0, 2),
        "verification_threshold": round(threshold, 4),
        "margin_threshold": round(margin_threshold, 4),
        "model_name": str(raw.get("model") or "hut_siglip"),
        "model_version": str(raw.get("model") or "hut_siglip"),
        "scoring_version": "siglip-image-category-binary-v3",
        "version": "siglip-image-category-binary-v3",
        "device": "remote",
        "labels": label_rows,
        "ui_percentages": [{"image_category": item["image_category"], "percentage": round((max(0.0, float(item["score"])) / total) * 100.0, 2)} for item in label_rows],
        "error": None,
    }


def remote_analyze_layout(image: np.ndarray, expand_text_rois: bool = False, auto_roi_mode: str = "text_line") -> Optional[Dict[str, Any]]:
    if _model_api_mode() == "hut":
        raw = _hut_post_image("layout", _hut_url("HUT_LAYOUT_URL") or "", _image_to_png_bytes(image))
        result = _normalize_hut_layout(raw, image)
        _log_normalized("layout")
        return result
    if not _runtime_url():
        return None
    return _post(
        "/runtime/layout/analyze",
        {
            "image": _image_to_data_url(image),
            "expand_text_rois": expand_text_rois,
            "auto_roi_mode": auto_roi_mode,
        },
    )


def remote_detect_text_boxes(image_path: str) -> Optional[Dict[str, Any]]:
    if _model_api_mode() == "hut":
        image_bytes, filename, content_type = _path_to_image_bytes(image_path)
        raw = _hut_post_image("text-detection", _hut_text_detection_url() or "", image_bytes, filename=filename, content_type=content_type)
        result = _normalize_hut_text_detection(raw, image_path)
        _log_normalized("text-detection")
        return result
    if not _runtime_url():
        return None
    return _post("/runtime/text/detect", {"image": _path_to_data_url(image_path)})


def remote_recognize_image(image: np.ndarray) -> Optional[Dict[str, Any]]:
    if _model_api_mode() == "hut":
        raw = _hut_post_image("text-recognition", _hut_url("HUT_TEXT_REC_URL") or "", _image_to_png_bytes(image))
        result = _normalize_hut_recognition(raw)
        _log_normalized("text-recognition")
        return result
    if not _runtime_url():
        return None
    return _post("/runtime/ocr/recognize", {"image": _image_to_data_url(image)})


def remote_recognize_images(images: List[np.ndarray]) -> Optional[Dict[str, Any]]:
    if _model_api_mode() == "hut":
        return {"results": [remote_recognize_image(image) or {} for image in images]}
    if not _runtime_url():
        return None
    return _post(
        "/runtime/ocr/recognize-batch",
        {"images": [_image_to_data_url(image) for image in images]},
        timeout=240.0,
    )


def remote_recognize_table(image: np.ndarray) -> Optional[Dict[str, Any]]:
    if _model_api_mode() == "hut":
        raw = _hut_post_image("table", _hut_table_url(), _image_to_png_bytes(image), timeout=240.0)
        result = _normalize_hut_table(raw)
        _log_normalized("table")
        return result
    if not _runtime_url():
        return None
    return _post(
        "/runtime/table/recognize-v2",
        {"image": _image_to_data_url(image)},
        timeout=240.0,
    )


def remote_verify_image_category(
    image_path: str,
    image_category: str,
    categories: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    if _model_api_mode() == "hut":
        labels = ",".join(str((item or {}).get("prompt") or (item or {}).get("label") or (item or {}).get("value") or "") for item in categories or [])
        image_bytes, filename, content_type = _path_to_image_bytes(image_path)
        raw = _hut_post_image(
            "siglip",
            _hut_url("HUT_SIGLIP_URL") or "",
            image_bytes,
            filename=filename,
            content_type=content_type,
            fields={"labels": labels},
            timeout=240.0,
        )
        result = _normalize_hut_siglip(raw, image_category, categories)
        _log_normalized("siglip")
        return result
    if not _runtime_url():
        return None
    return _post(
        "/runtime/siglip/verify-image-category",
        {
            "image": _path_to_data_url(image_path),
            "image_category": image_category,
            "categories": categories or [],
        },
        timeout=240.0,
    )
