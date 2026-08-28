from __future__ import annotations

import os

from fastapi import Request

from models.det_model import get_detector, predict_detection
from shared.api import IMAGE_REQUEST_OPENAPI, add_readiness_route, create_app, parse_image_request, run_image_inference
from shared.contracts import success_response

MODEL_NAME = os.getenv("DET_MODEL_NAME", "PP-OCRv6_medium_det")
SERVICE_NAME = "text-detection-model"
app = create_app("Text Detection API", MODEL_NAME, service_name=SERVICE_NAME)


@app.post("/api/v1/text-detections", tags=["Model inference"], openapi_extra=IMAGE_REQUEST_OPENAPI)
@app.post("/predict", include_in_schema=False)
async def predict(request: Request) -> dict:
    image = await parse_image_request(request)
    try:
        predictions = run_image_inference(predict_detection, image.path)
        return success_response(
            request,
            {"predictions": predictions},
            service=SERVICE_NAME,
            model=MODEL_NAME,
        )
    finally:
        image.cleanup()


add_readiness_route(app, get_detector)
