from __future__ import annotations

import asyncio
import os

from fastapi import Request

from pipeline.ocr_pipeline import predict_remote_ocr
from shared.api import IMAGE_REQUEST_OPENAPI, create_app, parse_image_request
from shared.contracts import request_id, success_response
from shared.upstream import get_readiness

MODEL_NAME = "PP-OCRv6_medium_det + th_PP-OCRv5_mobile_rec"
SERVICE_NAME = "custom-ocr-pipeline"
DET_SERVICE_URL = os.getenv("DET_SERVICE_URL", "http://localhost:8003")
REC_SERVICE_URL = os.getenv("REC_SERVICE_URL", "http://localhost:8004")
app = create_app("Custom Thai OCR Pipeline API", MODEL_NAME, service_name=SERVICE_NAME)


@app.post("/api/v1/ocr-results", tags=["Pipeline"], openapi_extra=IMAGE_REQUEST_OPENAPI)
@app.post("/predict", include_in_schema=False)
async def predict(request: Request) -> dict:
    image = await parse_image_request(request)
    try:
        result = await asyncio.to_thread(
            predict_remote_ocr,
            image.path,
            detector_url=DET_SERVICE_URL,
            recognizer_url=REC_SERVICE_URL,
            request_id=request_id(request),
        )
        return success_response(
            request,
            result,
            service=SERVICE_NAME,
            model=MODEL_NAME,
        )
    finally:
        image.cleanup()


@app.get("/api/v1/readiness", tags=["Operations"])
async def readiness(request: Request) -> dict:
    await asyncio.gather(
        asyncio.to_thread(get_readiness, DET_SERVICE_URL, request_id=request_id(request)),
        asyncio.to_thread(get_readiness, REC_SERVICE_URL, request_id=request_id(request)),
    )
    return success_response(
        request,
        {"status": "ready", "upstreams": [DET_SERVICE_URL, REC_SERVICE_URL]},
        service=SERVICE_NAME,
        model=MODEL_NAME,
    )
