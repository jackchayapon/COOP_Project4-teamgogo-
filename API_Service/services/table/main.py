from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

from fastapi import File, UploadFile
from paddleocr import TableStructureRecognition

from shared.api import create_app, remove_file, run_image_inference, save_upload
from shared.serialization import prediction_list
from shared.settings import device, model_dir

MODEL_NAME = os.getenv("TABLE_MODEL_NAME", "SLANeXt_wired")
app = create_app("Table Structure Recognition API", MODEL_NAME)


@lru_cache(maxsize=1)
def model() -> TableStructureRecognition:
    options: dict[str, Any] = {"model_name": MODEL_NAME, "device": device()}
    if directory := model_dir("TABLE_MODEL_DIR"):
        options["model_dir"] = directory
    return TableStructureRecognition(**options)


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict[str, Any]:
    path = await save_upload(image)
    try:
        return {"model": MODEL_NAME, "predictions": run_image_inference(lambda p: prediction_list(model().predict(p)), path)}
    finally:
        remove_file(path)
