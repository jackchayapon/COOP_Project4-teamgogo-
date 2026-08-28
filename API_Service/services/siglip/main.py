from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import torch
from fastapi import File, Form, HTTPException, UploadFile
from PIL import Image
from transformers import AutoModel, AutoProcessor

from shared.api import create_app, remove_file, save_upload
from shared.settings import model_dir

MODEL_NAME = os.getenv("SIGLIP_MODEL_NAME", "google/siglip-base-patch16-224")
app = create_app("SigLIP Zero-shot Classification API", MODEL_NAME)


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


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    labels: str = Form(..., description="Comma-separated candidate labels, e.g. invoice,receipt,id card"),
) -> dict[str, Any]:
    candidates = [label.strip() for label in labels.split(",") if label.strip()]
    if not candidates:
        raise HTTPException(status_code=422, detail="Provide at least one label")
    path = await save_upload(image)
    try:
        processor, model, target = components()
        with Image.open(path) as source:
            image_value = source.convert("RGB")
        inputs = processor(text=candidates, images=image_value, padding="max_length", return_tensors="pt")
        inputs = {key: value.to(target) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits_per_image[0]
            probabilities = torch.sigmoid(logits).detach().cpu().tolist()
        return {
            "model": MODEL_NAME,
            "predictions": [
                {"label": label, "score": score}
                for label, score in sorted(zip(candidates, probabilities), key=lambda item: item[1], reverse=True)
            ],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        remove_file(path)
