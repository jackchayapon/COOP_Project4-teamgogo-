import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

import cv2
import numpy as np

from .model_runtime_client import (
    ModelRuntimeUnavailableError,
    is_model_runtime_configured,
    model_runtime_configuration_error,
    remote_analyze_layout,
    remote_detect_text_boxes,
)


logger = logging.getLogger(__name__)


class LayoutAnalysisUnavailableError(RuntimeError):
    pass


@dataclass
class LayoutRegion:
    region_type: str
    x_ratio: float
    y_ratio: float
    width_ratio: float
    height_ratio: float
    confidence: float = 0.0


AUTO_ROI_EXPAND_TOP_PX = float(os.getenv("AUTO_ROI_EXPAND_TOP_PX", "8"))
AUTO_ROI_EXPAND_BOTTOM_PX = float(os.getenv("AUTO_ROI_EXPAND_BOTTOM_PX", "8"))
AUTO_ROI_EXPAND_LEFT_PX = float(os.getenv("AUTO_ROI_EXPAND_LEFT_PX", "8"))
AUTO_ROI_EXPAND_RIGHT_PX = float(os.getenv("AUTO_ROI_EXPAND_RIGHT_PX", "8"))
AUTO_ROI_MAX_NEIGHBOR_OVERLAP_RATIO = float(os.getenv("AUTO_ROI_MAX_NEIGHBOR_OVERLAP_RATIO", "0.15"))

AutoRoiMode = Literal["text_line"]


def _clamp_ratio(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _normalize_region_type(value: Any) -> str:
    label = str(value or "text").lower()
    if "table" in label and "title" not in label and "caption" not in label:
        return "table"
    if any(token in label for token in ("image", "figure", "pic", "seal", "logo", "chart")):
        return "image"
    return "text"


def _box_area(box: List[float]) -> float:
    return max(0.0, abs(float(box[2]) - float(box[0]))) * max(0.0, abs(float(box[3]) - float(box[1])))


def _box_width(box: List[float]) -> float:
    return max(0.0, abs(float(box[2]) - float(box[0])))


def _box_height(box: List[float]) -> float:
    return max(0.0, abs(float(box[3]) - float(box[1])))


def _intersection_area(box_a: List[float], box_b: List[float]) -> float:
    left = max(min(box_a[0], box_a[2]), min(box_b[0], box_b[2]))
    top = max(min(box_a[1], box_a[3]), min(box_b[1], box_b[3]))
    right = min(max(box_a[0], box_a[2]), max(box_b[0], box_b[2]))
    bottom = min(max(box_a[1], box_a[3]), max(box_b[1], box_b[3]))
    return max(0.0, right - left) * max(0.0, bottom - top)


def _median(values: List[float], fallback: float = 0.0) -> float:
    prepared = sorted(float(value) for value in values if np.isfinite(float(value)) and float(value) > 0)
    if not prepared:
        return fallback
    middle = len(prepared) // 2
    if len(prepared) % 2:
        return prepared[middle]
    return (prepared[middle - 1] + prepared[middle]) / 2.0


def _clip_box_to_image(box: List[float], image_width: int, image_height: int) -> List[float]:
    left = max(0.0, min(float(image_width), min(float(box[0]), float(box[2]))))
    top = max(0.0, min(float(image_height), min(float(box[1]), float(box[3]))))
    right = max(0.0, min(float(image_width), max(float(box[0]), float(box[2]))))
    bottom = max(0.0, min(float(image_height), max(float(box[1]), float(box[3]))))
    return [left, top, right, bottom]


def _is_tiny_text_fragment(box: List[float], median_height: float, median_area: float) -> bool:
    if median_height <= 0 or median_area <= 0:
        return False
    height = _box_height(box)
    area = _box_area(box)
    width = _box_width(box)
    return height <= median_height * 0.42 and area <= median_area * 0.28 and width <= median_height * 2.5


def _filter_tiny_text_fragments(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    text_boxes = [item["box"] for item in items if item.get("type") == "text"]
    if len(text_boxes) < 2:
        return items
    median_height = _median([_box_height(box) for box in text_boxes], 0.0)
    median_area = _median([_box_area(box) for box in text_boxes], 0.0)
    return [
        item
        for item in items
        if not (item.get("type") == "text" and _is_tiny_text_fragment(item["box"], median_height, median_area))
    ]


def _filter_nested_same_type_regions(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(items, key=lambda item: _box_area(item["box"]), reverse=True)
    kept: List[Dict[str, Any]] = []
    for item in ordered:
        box = item["box"]
        area = max(_box_area(box), 1.0)
        region_type = item.get("type")
        nested = False
        for existing in kept:
            if existing.get("type") != region_type:
                continue
            existing_box = existing["box"]
            existing_area = max(_box_area(existing_box), 1.0)
            if _intersection_area(box, existing_box) / area >= 0.88 and area / existing_area <= 0.72:
                nested = True
                break
        if not nested:
            kept.append(item)
    kept.sort(key=lambda item: (min(item["box"][1], item["box"][3]), min(item["box"][0], item["box"][2])))
    return kept


def _filter_auto_roi_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return _filter_nested_same_type_regions(_filter_tiny_text_fragments(items))


def _extract_score(item: Dict[str, Any]) -> float:
    for key in ("score", "confidence", "prob"):
        value = item.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _response_region_to_item(region: Dict[str, Any], image_width: int, image_height: int) -> Optional[Dict[str, Any]]:
    roi = region.get("roi") if isinstance(region.get("roi"), dict) else None
    bbox = region.get("bbox") if isinstance(region.get("bbox"), dict) else None
    try:
        if roi:
            left = float(roi.get("x_ratio") or 0.0) * image_width
            top = float(roi.get("y_ratio") or 0.0) * image_height
            right = left + float(roi.get("width_ratio") or 0.0) * image_width
            bottom = top + float(roi.get("height_ratio") or 0.0) * image_height
        elif bbox:
            left = float(bbox.get("x") or 0.0)
            top = float(bbox.get("y") or 0.0)
            right = left + float(bbox.get("width") or 0.0)
            bottom = top + float(bbox.get("height") or 0.0)
        else:
            return None
    except (TypeError, ValueError):
        return None
    return {
        "box": _clip_box_to_image([left, top, right, bottom], image_width, image_height),
        "type": _normalize_region_type(region.get("type") or region.get("data_type") or region.get("label")),
        "confidence": _extract_score(region),
        "region": region,
    }


def _filter_response_regions(regions: List[Dict[str, Any]], image_width: int, image_height: int) -> List[Dict[str, Any]]:
    items = []
    passthrough: List[Dict[str, Any]] = []
    for region in regions:
        item = _response_region_to_item(region, image_width, image_height)
        if item:
            items.append(item)
        else:
            passthrough.append(region)
    kept_regions = [item["region"] for item in _filter_auto_roi_items(items)]
    kept_regions.extend(passthrough)
    kept_regions.sort(
        key=lambda region: (
            float(((region.get("roi") if isinstance(region.get("roi"), dict) else {}) or {}).get("y_ratio") or 0.0),
            float(((region.get("roi") if isinstance(region.get("roi"), dict) else {}) or {}).get("x_ratio") or 0.0),
        )
    )
    return kept_regions


def _validated_remote_result(remote_result: Any, runtime_name: str) -> Dict[str, Any]:
    if remote_result is None:
        raise LayoutAnalysisUnavailableError(f"Remote {runtime_name} runtime returned no result.")
    if not isinstance(remote_result, dict):
        raise LayoutAnalysisUnavailableError(f"Remote {runtime_name} runtime returned an invalid response.")
    return remote_result


def analyze_layout(image: np.ndarray, expand_text_rois: bool = False, auto_roi_mode: AutoRoiMode = "text_line") -> Dict[str, Any]:
    if image is None or image.size == 0:
        raise ValueError("Invalid image for layout analysis.")

    logger.info("Using remote TextDetection runtime")
    if not is_model_runtime_configured():
        raise LayoutAnalysisUnavailableError(model_runtime_configuration_error())
    try:
        remote_result = remote_analyze_layout(image, expand_text_rois=expand_text_rois, auto_roi_mode="text_line")
    except ModelRuntimeUnavailableError as error:
        raise LayoutAnalysisUnavailableError(str(error)) from error
    except Exception as error:
        raise LayoutAnalysisUnavailableError(str(error)) from error

    result = _validated_remote_result(remote_result, "TextDetection")
    remote_regions = result.get("regions")
    if isinstance(remote_regions, list):
        height, width = image.shape[:2]
        result = {
            **result,
            "regions": _filter_response_regions([region for region in remote_regions if isinstance(region, dict)], width, height),
        }
    return result


def detect_text_boxes(image_path: str) -> Dict[str, Any]:
    logger.info("Using remote TextDetection runtime")
    if not is_model_runtime_configured():
        raise LayoutAnalysisUnavailableError(model_runtime_configuration_error())
    try:
        remote_result = remote_detect_text_boxes(image_path)
    except ModelRuntimeUnavailableError as error:
        raise LayoutAnalysisUnavailableError(str(error)) from error
    except Exception as error:
        raise LayoutAnalysisUnavailableError(str(error)) from error

    result = _validated_remote_result(remote_result, "TextDetection")
    remote_regions = result.get("regions")
    if isinstance(remote_regions, list):
        image = cv2.imread(image_path)
        if image is not None and image.size > 0:
            height, width = image.shape[:2]
            result = {
                **result,
                "regions": _filter_response_regions([region for region in remote_regions if isinstance(region, dict)], width, height),
            }
    return result
