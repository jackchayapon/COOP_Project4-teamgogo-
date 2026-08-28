from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import requests
import streamlit as st


@dataclass(frozen=True)
class ModelService:
    label: str
    url: str
    description: str
    requires_labels: bool = False


def endpoint(env_name: str, default: str) -> str:
    return os.getenv(env_name, default).rstrip("/")


SERVICES: dict[str, ModelService] = {
    "layout": ModelService(
        "PP-DocLayoutV3",
        endpoint("LAYOUT_URL", "http://localhost:8001"),
        "หาโครงสร้างเอกสาร เช่น title, text, table และ image",
    ),
    "det_v5": ModelService(
        "PP-OCRv5 server detection",
        endpoint("DET_V5_URL", "http://localhost:8002"),
        "ตรวจหาตำแหน่งข้อความด้วย PP-OCRv5 server det",
    ),
    "det_v6": ModelService(
        "PP-OCRv6 medium detection",
        endpoint("DET_V6_URL", "http://localhost:8003"),
        "ตรวจหาตำแหน่งข้อความด้วย PP-OCRv6 medium det",
    ),
    "rec_th": ModelService(
        "Thai text recognition",
        endpoint("REC_TH_URL", "http://localhost:8004"),
        "อ่านข้อความจากภาพที่ crop มาแล้วหนึ่งบรรทัดหรือหนึ่งคำ",
    ),
    "ocr_custom": ModelService(
        "Custom Thai OCR pipeline",
        endpoint("OCR_CUSTOM_URL", "http://localhost:8005"),
        "det → perspective crop → Thai recognition",
    ),
    "ocr_paddle": ModelService(
        "PaddleOCR Thai OCR pipeline",
        endpoint("OCR_PADDLE_URL", "http://localhost:8006"),
        "pipeline PaddleOCR ที่ตั้งค่า threshold ตามโปรเจกต์",
    ),
    "table_wired": ModelService(
        "SLANeXt wired",
        endpoint("TABLE_WIRED_URL", "http://localhost:8007"),
        "อ่านโครงสร้างตารางที่มีเส้นตาราง",
    ),
    "table_wireless": ModelService(
        "SLANeXt wireless",
        endpoint("TABLE_WIRELESS_URL", "http://localhost:8008"),
        "อ่านโครงสร้างตารางที่ไม่มีเส้นตาราง",
    ),
    "siglip": ModelService(
        "SigLIP",
        endpoint("SIGLIP_URL", "http://localhost:8009"),
        "zero-shot image classification จาก labels ที่กำหนด",
        requires_labels=True,
    ),
}


def get_health(service: ModelService) -> tuple[bool, str]:
    try:
        response = requests.get(f"{service.url}/health", timeout=3)
        if response.ok:
            return True, str(response.json().get("device", "ready"))
        return False, f"HTTP {response.status_code}"
    except requests.RequestException:
        return False, "offline"


def call_prediction(service: ModelService, upload: Any, labels: str) -> dict[str, Any]:
    form: dict[str, str] = {"labels": labels} if service.requires_labels else {}
    files = {"image": (upload.name, upload.getvalue(), upload.type or "image/png")}
    try:
        response = requests.post(
            f"{service.url}/predict", files=files, data=form, timeout=180
        )
    except requests.RequestException as exc:
        return {"error": f"เชื่อมต่อ {service.url} ไม่ได้: {exc}"}

    try:
        body = response.json()
    except ValueError:
        body = {"raw_response": response.text}
    if not response.ok:
        return {"error": f"HTTP {response.status_code}", "response": body}
    return body


st.set_page_config(page_title="OCR Model API Demo", page_icon="📄", layout="wide")
st.title("📄 OCR Model API Demo")
st.caption("อัปโหลดภาพหนึ่งไฟล์ แล้วเลือก model API ที่ต้องการทดสอบ")

with st.sidebar:
    st.header("สถานะ services")
    if st.button("รีเฟรชสถานะ"):
        st.cache_data.clear()
    for service in SERVICES.values():
        online, message = get_health(service)
        if online:
            st.success(f"{service.label}: {message}")
        else:
            st.error(f"{service.label}: {message}")

upload = st.file_uploader("รูปภาพ", type=["png", "jpg", "jpeg", "webp", "bmp"])
selected = st.multiselect(
    "เลือก service ที่จะทดสอบ",
    options=list(SERVICES),
    default=["ocr_paddle"],
    format_func=lambda key: SERVICES[key].label,
)

needs_labels = any(SERVICES[key].requires_labels for key in selected)
labels = ""
if needs_labels:
    labels = st.text_input(
        "SigLIP candidate labels",
        value="invoice,receipt,identity card,bank statement",
        help="คั่นแต่ละ label ด้วย comma",
    )

if upload is not None:
    preview, results = st.columns([1, 2])
    with preview:
        st.image(upload, caption=upload.name, use_container_width=True)
    with results:
        st.info(f"ไฟล์: {upload.name} ({upload.size:,} bytes)")

run = st.button("ทดสอบ API", type="primary", disabled=upload is None or not selected)
if run and upload is not None:
    if "siglip" in selected and not [item.strip() for item in labels.split(",") if item.strip()]:
        st.error("SigLIP ต้องกำหนด candidate labels อย่างน้อยหนึ่งค่า")
    else:
        for key in selected:
            service = SERVICES[key]
            with st.expander(service.label, expanded=True):
                st.caption(f"`POST {service.url}/predict` — {service.description}")
                with st.spinner(f"กำลังเรียก {service.label}..."):
                    response = call_prediction(service, upload, labels)
                if "error" in response:
                    st.error(response["error"])
                    if "response" in response:
                        st.json(response["response"])
                else:
                    st.success("สำเร็จ")
                    st.json(response)
                    st.download_button(
                        "ดาวน์โหลดผลลัพธ์ JSON",
                        data=json.dumps(response, ensure_ascii=False, indent=2),
                        file_name=f"{key}_result.json",
                        mime="application/json",
                        key=f"download-{key}",
                    )

st.divider()
st.caption("API documentation: เปิด `http://localhost:8001/docs` ถึง `http://localhost:8009/docs`")
