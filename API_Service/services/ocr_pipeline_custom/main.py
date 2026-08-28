from __future__ import annotations

from fastapi import File, UploadFile

from pipeline.ocr_pipeline import predict_custom_ocr
from shared.api import create_app, remove_file, run_image_inference, save_upload

app = create_app("Custom Thai OCR Pipeline API", "PP-OCRv6_medium_det + th_PP-OCRv5_mobile_rec")


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict:
    path = await save_upload(image)
    try:
        return run_image_inference(predict_custom_ocr, path)
    finally:
        remove_file(path)
