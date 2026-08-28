from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import numpy as np


def to_jsonable(value: Any) -> Any:
    """Convert PaddleOCR/PyTorch result objects and NumPy values to JSON values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "json"):
        raw = value.json
        raw = raw() if callable(raw) else raw
        if isinstance(raw, str):
            return to_jsonable(json.loads(raw))
        return to_jsonable(raw)
    if hasattr(value, "to_dict"):
        return to_jsonable(value.to_dict())
    if hasattr(value, "item") and callable(value.item):
        try:
            return to_jsonable(value.item())
        except (ValueError, RuntimeError):
            pass
    if hasattr(value, "__dict__"):
        return to_jsonable(vars(value))
    return value


def prediction_list(predictions: Any) -> list[Any]:
    return [to_jsonable(prediction) for prediction in predictions]
