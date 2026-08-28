from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile


def create_app(title: str, model_name: str) -> FastAPI:
    app = FastAPI(title=title, version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": model_name, "device": os.getenv("MODEL_DEVICE", "gpu:0")}

    return app


async def save_upload(image: UploadFile = File(...)) -> Path:
    """Save one image upload to a temporary file and return its path."""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Only image uploads are supported")
    suffix = Path(image.filename or "upload.png").suffix or ".png"
    try:
        data = await image.read()
        if not data:
            raise HTTPException(status_code=422, detail="Uploaded image is empty")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(data)
            return Path(handle.name)
    finally:
        await image.close()


def remove_file(path: Path) -> None:
    path.unlink(missing_ok=True)


def run_image_inference(handler: Callable[[str], Any], path: Path) -> Any:
    try:
        return handler(str(path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"Model weights are unavailable: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
