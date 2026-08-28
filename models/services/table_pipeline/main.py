from __future__ import annotations

import asyncio
import os

from fastapi import Request

from pipeline.table_pipeline import analyze_grid, assemble_table_result
from shared.api import IMAGE_REQUEST_OPENAPI, create_app, parse_bool, parse_image_request
from shared.contracts import request_id, success_response
from shared.upstream import get_readiness, post_images


MODEL_NAME = "SLANeXt wired/wireless + OCR"
SERVICE_NAME = "table-recognition-pipeline"
WIRED_SERVICE_URL = os.getenv("TABLE_WIRED_SERVICE_URL", "http://localhost:8007")
WIRELESS_SERVICE_URL = os.getenv("TABLE_WIRELESS_SERVICE_URL", "http://localhost:8008")
OCR_SERVICE_URL = os.getenv("OCR_SERVICE_URL", "http://localhost:8005")
app = create_app("Table Recognition Pipeline API", MODEL_NAME, service_name=SERVICE_NAME)


@app.post("/api/v1/table-results", tags=["Pipeline"], openapi_extra=IMAGE_REQUEST_OPENAPI)
async def table_results(request: Request) -> dict:
    image = await parse_image_request(request)
    try:
        mode = str(image.fields.get("table_mode", "auto")).strip().lower()
        include_ocr = parse_bool(image.fields.get("include_ocr"), field="include_ocr", default=True)
        calls: list[tuple[str, asyncio.Future]] = []
        if mode in {"auto", "wired"}:
            calls.append(("wired", asyncio.to_thread(post_images, WIRED_SERVICE_URL, "/api/v1/table-structures", [image.path], request_id=request_id(request))))
        if mode in {"auto", "wireless"}:
            calls.append(("wireless", asyncio.to_thread(post_images, WIRELESS_SERVICE_URL, "/api/v1/table-structures", [image.path], request_id=request_id(request))))
        if mode not in {"auto", "wired", "wireless"}:
            assemble_table_result(mode=mode, wired=None, wireless=None, ocr=None, grid={"detected": False, "confidence": 0.0})
        if include_ocr:
            calls.append(("ocr", asyncio.to_thread(post_images, OCR_SERVICE_URL, "/api/v1/ocr-results", [image.path], request_id=request_id(request))))
        values = await asyncio.gather(*(call for _, call in calls))
        results = {name: value for (name, _), value in zip(calls, values)}
        grid = await asyncio.to_thread(analyze_grid, image.path)
        result = assemble_table_result(
            mode=mode,
            wired=results.get("wired"),
            wireless=results.get("wireless"),
            ocr=results.get("ocr"),
            grid=grid,
        )
        return success_response(request, result, service=SERVICE_NAME, model=MODEL_NAME)
    finally:
        image.cleanup()


@app.get("/api/v1/readiness", tags=["Operations"])
async def readiness(request: Request) -> dict:
    urls = [WIRED_SERVICE_URL, WIRELESS_SERVICE_URL, OCR_SERVICE_URL]
    await asyncio.gather(*(asyncio.to_thread(get_readiness, url, request_id=request_id(request)) for url in urls))
    return success_response(request, {"status": "ready", "upstreams": urls}, service=SERVICE_NAME, model=MODEL_NAME)
