from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import requests
import streamlit as st


@dataclass(frozen=True)
class APIService:
    label: str
    base_url: str
    path: str
    description: str
    form_kind: str = "image"


def endpoint(env_name: str, default: str) -> str:
    return os.getenv(env_name, default).rstrip("/")


GATEWAY_URL = endpoint("GATEWAY_URL", "http://localhost:8080")


SERVICES: dict[str, APIService] = {
    "layout_pipeline": APIService("Gateway: document layout", GATEWAY_URL, "/api/v1/document-layouts", "Layout + text detection + ROI filtering", "layout"),
    "ocr_custom": APIService("Gateway: custom OCR", GATEWAY_URL, "/api/v1/ocr-results?engine=custom", "Detector service → crop → batch recognition service"),
    "ocr_paddle": APIService("Gateway: PaddleOCR", GATEWAY_URL, "/api/v1/ocr-results?engine=paddle", "PaddleOCR detection + Thai recognition", "ocr"),
    "table_pipeline": APIService("Gateway: table pipeline", GATEWAY_URL, "/api/v1/table-results", "Wired/wireless candidate selection + grid analysis + OCR", "table"),
    "image_verification": APIService("Gateway: image verification", GATEWAY_URL, "/api/v1/image-verifications", "SigLIP category verification with threshold and margin", "verification"),
    "layout": APIService("PP-DocLayoutV3 model", endpoint("LAYOUT_URL", "http://localhost:8001"), "/api/v1/layout-predictions", "Raw layout model"),
    "det_v5": APIService("PP-OCRv5 detector", endpoint("DET_V5_URL", "http://localhost:8002"), "/api/v1/text-detections", "Raw PP-OCRv5 detection model"),
    "det_v6": APIService("PP-OCRv6 detector", endpoint("DET_V6_URL", "http://localhost:8003"), "/api/v1/text-detections", "Raw PP-OCRv6 detection model"),
    "rec_th": APIService("Thai text recognition", endpoint("REC_TH_URL", "http://localhost:8004"), "/api/v1/text-recognitions", "Recognition-only model; use a cropped text image"),
    "table_wired": APIService("SLANeXt wired model", endpoint("TABLE_WIRED_URL", "http://localhost:8007"), "/api/v1/table-structures", "Raw wired table structure model"),
    "table_wireless": APIService("SLANeXt wireless model", endpoint("TABLE_WIRELESS_URL", "http://localhost:8008"), "/api/v1/table-structures", "Raw wireless table structure model"),
    "siglip": APIService("SigLIP classifier", endpoint("SIGLIP_URL", "http://localhost:8009"), "/api/v1/image-classifications", "Raw zero-shot classifier", "classification"),
}


def get_health(service: APIService) -> tuple[bool, str]:
    try:
        response = requests.get(f"{service.base_url}/api/v1/health", timeout=3)
        body = response.json()
        if response.ok:
            data = body.get("data", {})
            return True, str(data.get("device", "online"))
        error = body.get("error", {})
        return False, str(error.get("code") or f"HTTP {response.status_code}")
    except (requests.RequestException, ValueError):
        return False, "offline"


def call_api(service: APIService, upload: Any, fields: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    files = {"image": (upload.name, upload.getvalue(), upload.type or "image/png")}
    form = {
        key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        for key, value in fields.items()
    }
    try:
        response = requests.post(
            f"{service.base_url}{service.path}",
            files=files,
            data=form,
            timeout=300,
        )
    except requests.RequestException as exc:
        return 0, {"error": {"code": "DEMO_CONNECTION_ERROR", "message": str(exc)}}
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"error": {"code": "INVALID_JSON", "message": response.text}}


st.set_page_config(page_title="Model API v1 Demo", page_icon="📄", layout="wide")
st.title("📄 Model API v1 Demo")
st.caption("ทดสอบ leaf model services และ pipeline services ด้วยสัญญา API v1")

with st.sidebar:
    st.header("สถานะ services")
    if st.button("รีเฟรชสถานะ"):
        st.cache_data.clear()
    for service in SERVICES.values():
        online, message = get_health(service)
        (st.success if online else st.error)(f"{service.label}: {message}")

upload = st.file_uploader("รูปภาพ", type=["png", "jpg", "jpeg", "webp", "bmp"])
selected_key = st.selectbox("API ที่ต้องการทดสอบ", list(SERVICES), format_func=lambda key: SERVICES[key].label)
selected = SERVICES[selected_key]
st.info(f"POST {selected.base_url}{selected.path} — {selected.description}")

fields: dict[str, Any] = {}
if selected.form_kind == "layout":
    fields["expand_text_rois"] = st.checkbox("Expand text ROIs", value=False)
    fields["auto_roi_mode"] = st.selectbox("Auto ROI mode", ["text-line", "layout", "hybrid"])
elif selected.form_kind == "ocr":
    fields["text_det_unclip_ratio"] = st.number_input("Unclip ratio", 0.1, 10.0, 2.0)
    fields["text_det_thresh"] = st.number_input("Detection threshold", 0.0, 1.0, 0.25)
    fields["text_det_box_thresh"] = st.number_input("Box threshold", 0.0, 1.0, 0.60)
elif selected.form_kind == "table":
    fields["table_mode"] = st.selectbox("Table mode", ["auto", "wired", "wireless"])
    fields["include_ocr"] = st.checkbox("Include OCR", value=True)
elif selected.form_kind == "classification":
    fields["labels"] = st.text_input("Candidate labels/prompts", "invoice,receipt,identity card")
elif selected.form_kind == "verification":
    fields["image_category"] = st.selectbox(
        "Expected category",
        ["company_logo", "official_stamp", "signature", "qr_code", "barcode", "portrait", "government_emblem", "thailand_symbol"],
    )

if upload is not None:
    left, right = st.columns([1, 2])
    with left:
        st.image(upload, caption=upload.name, use_container_width=True)
    with right:
        st.write(f"ขนาดไฟล์: {upload.size:,} bytes")

if st.button("ทดสอบ API", type="primary", disabled=upload is None):
    with st.spinner(f"กำลังเรียก {selected.label}..."):
        status, result = call_api(selected, upload, fields)
    if 200 <= status < 300:
        st.success(f"สำเร็จ — HTTP {status}")
    else:
        st.error(f"ไม่สำเร็จ — {'connection error' if status == 0 else f'HTTP {status}'}")
    st.json(result)
    st.download_button(
        "ดาวน์โหลด JSON",
        json.dumps(result, ensure_ascii=False, indent=2),
        file_name=f"{selected_key}_result.json",
        mime="application/json",
    )

st.divider()
st.caption("OpenAPI: เปิด /docs ที่พอร์ตของแต่ละ service เช่น http://localhost:8010/docs")
