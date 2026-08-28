from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from shared.contracts import ModelAPIError


def _numbers(value: Any, key: str = "") -> list[float]:
    values: list[float] = []
    if isinstance(value, dict):
        for child_key, child in value.items():
            if any(token in child_key.lower() for token in ("score", "confidence")):
                if isinstance(child, (int, float)) and 0 <= float(child) <= 1:
                    values.append(float(child))
                elif isinstance(child, list):
                    values.extend(float(item) for item in child if isinstance(item, (int, float)) and 0 <= float(item) <= 1)
            values.extend(_numbers(child, child_key))
    elif isinstance(value, list):
        for child in value:
            values.extend(_numbers(child, key))
    return values


def _candidate(name: str, data: dict[str, Any], grid: dict[str, Any]) -> dict[str, Any]:
    predictions = data.get("predictions") or []
    confidence_values = _numbers(predictions)
    confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
    content_size = len(str(predictions))
    grid_bias = 0.0
    if name == "wired" and grid["detected"]:
        grid_bias = 0.15 * grid["confidence"]
    if name == "wireless" and not grid["detected"]:
        grid_bias = 0.08
    quality_score = min(1.0, confidence * 0.75 + min(content_size / 10000, 1.0) * 0.17 + grid_bias)
    return {
        "name": name,
        "quality_score": round(quality_score, 6),
        "mean_model_confidence": round(confidence, 6),
        "prediction_count": len(predictions),
        "result": data,
    }


def _line_groups(projection: np.ndarray, threshold: float) -> list[int]:
    positions = np.where(projection >= threshold)[0].tolist()
    groups: list[list[int]] = []
    for position in positions:
        if not groups or position - groups[-1][-1] > 3:
            groups.append([position])
        else:
            groups[-1].append(position)
    return [int(sum(group) / len(group)) for group in groups]


def analyze_grid(image_path: Path) -> dict[str, Any]:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ModelAPIError(422, "INVALID_IMAGE", "OpenCV could not decode the table image.")
    height, width = image.shape
    binary = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, width // 24), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, height // 24)))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    horizontal_lines = _line_groups(np.mean(horizontal > 0, axis=1), 0.25)
    vertical_lines = _line_groups(np.mean(vertical > 0, axis=0), 0.25)
    intersections = cv2.bitwise_and(horizontal, vertical)
    intersection_ratio = float(np.count_nonzero(intersections)) / max(1, height * width)
    confidence = min(1.0, (len(horizontal_lines) / 4) * 0.4 + (len(vertical_lines) / 3) * 0.4 + min(intersection_ratio * 500, 1.0) * 0.2)
    return {
        "detected": len(horizontal_lines) >= 2 and len(vertical_lines) >= 2,
        "confidence": round(confidence, 6),
        "horizontal_lines": horizontal_lines,
        "vertical_lines": vertical_lines,
        "intersection_ratio": round(intersection_ratio, 8),
    }


def _find_first(value: Any, keys: set[str]) -> Any:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in keys and child not in (None, "", []):
                return child
        for child in value.values():
            found = _find_first(child, keys)
            if found not in (None, "", []):
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_first(child, keys)
            if found not in (None, "", []):
                return found
    return None


def assemble_table_result(
    *,
    mode: str,
    wired: dict[str, Any] | None,
    wireless: dict[str, Any] | None,
    ocr: dict[str, Any] | None,
    grid: dict[str, Any],
) -> dict[str, Any]:
    if mode not in {"auto", "wired", "wireless"}:
        raise ModelAPIError(
            422,
            "VALIDATION_ERROR",
            "table_mode must be auto, wired, or wireless.",
            details=[{"field": "table_mode", "received": mode}],
        )
    candidates = []
    if wired is not None:
        candidates.append(_candidate("wired", wired, grid))
    if wireless is not None:
        candidates.append(_candidate("wireless", wireless, grid))
    if not candidates:
        raise ModelAPIError(502, "TABLE_CANDIDATES_EMPTY", "No table model returned a candidate.")
    selected = max(candidates, key=lambda item: item["quality_score"])
    table_html = _find_first(selected["result"], {"table_html", "html", "pred_html"})
    table_rows = _find_first(selected["result"], {"table_rows", "rows", "cells"})
    return {
        "table_mode": mode,
        "selected_method": selected["name"],
        "quality_score": selected["quality_score"],
        "structure": selected["result"],
        "table_html": table_html,
        "table_rows": table_rows,
        "ocr": ocr,
        "grid_analysis": grid,
        "candidates": [
            {key: value for key, value in candidate.items() if key != "result"}
            for candidate in candidates
        ],
    }
