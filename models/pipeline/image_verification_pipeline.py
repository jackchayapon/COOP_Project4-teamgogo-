from __future__ import annotations

from typing import Any

from shared.contracts import ModelAPIError


DEFAULT_CATEGORIES: list[dict[str, Any]] = [
    {"value": "company_logo", "label": "Company logo", "prompt": "This is a photo of a company logo.", "match_threshold": 0.50, "margin_threshold": 0.05, "enabled": True},
    {"value": "official_stamp", "label": "Official stamp", "prompt": "This is a photo of an official ink stamp on a document.", "match_threshold": 0.50, "margin_threshold": 0.05, "enabled": True},
    {"value": "signature", "label": "Signature", "prompt": "This is a photo of a handwritten signature.", "match_threshold": 0.45, "margin_threshold": 0.04, "enabled": True},
    {"value": "qr_code", "label": "QR Code", "prompt": "This is a photo of a QR code.", "match_threshold": 0.55, "margin_threshold": 0.05, "enabled": True},
    {"value": "barcode", "label": "Barcode", "prompt": "This is a photo of a linear barcode.", "match_threshold": 0.55, "margin_threshold": 0.05, "enabled": True},
    {"value": "portrait", "label": "Portrait", "prompt": "This is a portrait photo of a real person.", "match_threshold": 0.45, "margin_threshold": 0.04, "enabled": True},
    {"value": "government_emblem", "label": "Thai Garuda", "prompt": "This is a photo of the Thai Garuda government emblem.", "match_threshold": 0.40, "margin_threshold": 0.03, "enabled": True},
    {"value": "thailand_symbol", "label": "Thailand symbol", "prompt": "This is a recognizable symbol associated with Thailand.", "match_threshold": 0.40, "margin_threshold": 0.03, "enabled": True},
]


def normalize_categories(value: Any) -> list[dict[str, Any]]:
    categories = DEFAULT_CATEGORIES if value is None else value
    if not isinstance(categories, list):
        raise ModelAPIError(
            422,
            "VALIDATION_ERROR",
            "categories must be a JSON array.",
            details=[{"field": "categories", "issue": "array_required"}],
        )
    normalized: list[dict[str, Any]] = []
    for index, category in enumerate(categories):
        if not isinstance(category, dict):
            raise ModelAPIError(
                422,
                "VALIDATION_ERROR",
                "Every category must be an object.",
                details=[{"field": f"categories.{index}", "issue": "object_required"}],
            )
        if category.get("enabled", True) is False:
            continue
        value_name = str(category.get("value", "")).strip()
        prompt = str(category.get("prompt", "")).strip()
        if not value_name or not prompt:
            raise ModelAPIError(
                422,
                "VALIDATION_ERROR",
                "Each category requires value and prompt.",
                details=[{"field": f"categories.{index}", "issue": "value_and_prompt_required"}],
            )
        normalized.append(
            {
                "value": value_name,
                "label": str(category.get("label") or value_name),
                "prompt": prompt,
                "match_threshold": float(category.get("match_threshold", 0.5)),
                "margin_threshold": float(category.get("margin_threshold", 0.05)),
            }
        )
    if not normalized:
        raise ModelAPIError(422, "NO_ACTIVE_CATEGORIES", "At least one category must be enabled.")
    return normalized


def verify_classification(
    *,
    target_value: str,
    categories: list[dict[str, Any]],
    classification: dict[str, Any],
) -> dict[str, Any]:
    target = next((item for item in categories if item["value"] == target_value), None)
    if target is None:
        raise ModelAPIError(
            422,
            "CATEGORY_NOT_FOUND",
            "image_category is not present in categories.",
            details=[{"field": "image_category", "received": target_value}],
        )
    prompt_map = {item["prompt"]: item for item in categories}
    ranked = []
    for prediction in classification.get("predictions") or []:
        category = prompt_map.get(str(prediction.get("label")))
        if category:
            ranked.append({**category, "score": float(prediction.get("score", 0.0))})
    if not ranked:
        raise ModelAPIError(502, "CLASSIFICATION_EMPTY", "SigLIP did not return category scores.")
    target_rank = next((index + 1 for index, item in enumerate(ranked) if item["value"] == target_value), 0)
    target_result = next(item for item in ranked if item["value"] == target_value)
    second_score = ranked[1]["score"] if len(ranked) > 1 else 0.0
    margin = target_result["score"] - second_score if target_rank == 1 else target_result["score"] - ranked[0]["score"]
    passed = (
        target_rank == 1
        and target_result["score"] >= target["match_threshold"]
        and margin >= target["margin_threshold"]
    )
    return {
        "passed": passed,
        "status": "matched" if passed else "mismatched",
        "failure_reason": None if passed else "rank_score_or_margin_threshold_failed",
        "image_category": target_value,
        "image_category_label": target["label"],
        "predicted_category": ranked[0]["value"],
        "predicted_label": ranked[0]["label"],
        "score": round(target_result["score"], 6),
        "target_rank": target_rank,
        "score_margin": round(margin, 6),
        "verification_threshold": target["match_threshold"],
        "margin_threshold": target["margin_threshold"],
        "rankings": ranked,
    }
