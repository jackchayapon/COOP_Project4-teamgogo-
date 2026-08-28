from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any

import torch
from fastapi import Request
from PIL import Image
from transformers import AutoModel, AutoProcessor

from shared.api import IMAGE_REQUEST_OPENAPI, add_readiness_route, create_app, parse_image_request
from shared.contracts import ModelAPIError, success_response
from shared.settings import model_dir

MODEL_NAME = os.getenv("SIGLIP_MODEL_NAME", "google/siglip-base-patch16-224")
SERVICE_NAME = "siglip-classification-model"
app = create_app("SigLIP Zero-shot Classification API", MODEL_NAME, service_name=SERVICE_NAME)


def _torch_device() -> str:
    configured = os.getenv("MODEL_DEVICE", "gpu:0")
    if configured.startswith("gpu") or configured.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("MODEL_DEVICE requests GPU but CUDA is not available")
        index = configured.split(":", 1)[1] if ":" in configured else "0"
        return f"cuda:{index}"
    return "cpu"


@lru_cache(maxsize=1)
def components() -> tuple[Any, Any, str]:
    source = model_dir("SIGLIP_MODEL_DIR") or MODEL_NAME
    target = _torch_device()
    processor = AutoProcessor.from_pretrained(source)
    model = AutoModel.from_pretrained(source).eval().to(target)
    return processor, model, target


@app.post("/api/v1/image-classifications", tags=["Model inference"], openapi_extra=IMAGE_REQUEST_OPENAPI)
@app.post("/predict", include_in_schema=False)
async def predict(request: Request) -> dict[str, Any]:
    image = await parse_image_request(request)
    labels_value = image.fields.get("labels")
    if isinstance(labels_value, str):
        stripped = labels_value.strip()
        if stripped.startswith("["):
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                image.cleanup()
                raise ModelAPIError(
                    422,
                    "VALIDATION_ERROR",
                    "labels contains invalid JSON.",
                    details=[{"field": "labels", "issue": "invalid_json"}],
                ) from exc
            candidates = [str(label).strip() for label in decoded if str(label).strip()] if isinstance(decoded, list) else []
        else:
            candidates = [label.strip() for label in stripped.split(",") if label.strip()]
    elif isinstance(labels_value, list):
        candidates = [str(label).strip() for label in labels_value if str(label).strip()]
    else:
        candidates = []
    if not candidates:
        image.cleanup()
        raise ModelAPIError(
            422,
            "LABELS_REQUIRED",
            "Provide at least one candidate label or prompt.",
            details=[{"field": "labels", "issue": "required"}],
        )
    try:
        processor, model, target = components()
        with Image.open(image.path) as source:
            image_value = source.convert("RGB")
        inputs = processor(text=candidates, images=image_value, padding="max_length", return_tensors="pt")
        inputs = {key: value.to(target) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits_per_image[0]
            probabilities = torch.sigmoid(logits).detach().cpu().tolist()
        predictions = [
            {"label": label, "score": score}
            for label, score in sorted(zip(candidates, probabilities), key=lambda item: item[1], reverse=True)
        ]
        return success_response(
            request,
            {"predictions": predictions, "device": target},
            service=SERVICE_NAME,
            model=MODEL_NAME,
        )
    except Exception as exc:
        if isinstance(exc, ModelAPIError):
            raise
        raise ModelAPIError(
            500,
            "MODEL_INFERENCE_FAILED",
            "SigLIP could not complete inference.",
            details=[{"reason": str(exc)[:500]}],
        ) from exc
    finally:
        image.cleanup()


add_readiness_route(app, components)
