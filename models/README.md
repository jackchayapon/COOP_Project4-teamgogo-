# GPU Model API Platform

ระบบ FastAPI สำหรับ OCR, document layout, table recognition และ SigLIP ที่แยกเป็น 3 ชั้น:

1. **Gateway** เป็น public API URL เดียวที่พอร์ต `8080`
2. **Pipeline services** ต่อผลจากหลายโมเดลและเก็บ business logic
3. **Leaf model services** ทำ inference เพียงโมเดลเดียวและ scale แยกกันได้

แนวทาง response, URI naming และ versioning อ้างอิง [API Design Checklist ของ BorntoDev](https://www.borntodev.com/2026/05/13/api-design-checklist/)

```text
Client → Gateway :8080
            ├─ document-layout pipeline :8010 → layout :8001 + detector :8003
            ├─ custom OCR pipeline :8005   → detector :8003 + recognizer :8004
            ├─ PaddleOCR pipeline :8006    → integrated PaddleOCR
            ├─ table pipeline :8011        → wired :8007 + wireless :8008 + grid analysis + OCR :8005
            └─ verification :8012          → SigLIP :8009
```

## Public API v1

เรียกผ่าน `http://localhost:8080`:

| Method | URI | หน้าที่ | Fields เพิ่มเติม |
| --- | --- | --- | --- |
| GET | `/api/v1/health` | process health | - |
| GET | `/api/v1/readiness` | ตรวจ pipeline และ upstream models | - |
| GET | `/api/v1/services` | รายการ public resources | - |
| POST | `/api/v1/document-layouts` | layout + text ROI | `expand_text_rois`, `auto_roi_mode` |
| POST | `/api/v1/ocr-results?engine=custom` | OCR แบบต่อ detector/recognizer services | - |
| POST | `/api/v1/ocr-results?engine=paddle` | PaddleOCR integrated pipeline | threshold fields |
| POST | `/api/v1/table-results` | wired/wireless selection + OCR | `table_mode`, `include_ocr` |
| POST | `/api/v1/image-verifications` | ตรวจ expected category ด้วย SigLIP | `image_category`, `categories` |

Swagger UI: `http://localhost:8080/docs`

### Gateway readiness แบบ partial deployment

Gateway ตรวจเฉพาะ pipeline ที่เปิดใช้งานจริงได้ด้วย environment variables:

```text
GATEWAY_ENABLED_PIPELINES=ocr-custom,image-verification
GATEWAY_REQUIRED_PIPELINES=ocr-custom
GATEWAY_READINESS_TIMEOUT_SECONDS=10
```

ชื่อที่รองรับคือ `layout`, `ocr-custom`, `ocr-paddle`, `table` และ `image-verification` หากไม่กำหนด `GATEWAY_ENABLED_PIPELINES` จะตรวจทั้งหมด

- ทุก pipeline พร้อม: HTTP `200`, status `ready`
- มีบาง optional pipeline ไม่พร้อม: HTTP `200`, status `degraded`
- required pipeline ไม่พร้อม หรือไม่มี pipeline ใดพร้อมเลย: HTTP `503`

ตัวอย่างสำหรับ Server ที่เปิดเฉพาะ Custom OCR:

```cmd
set GATEWAY_ENABLED_PIPELINES=ocr-custom
set GATEWAY_REQUIRED_PIPELINES=ocr-custom
scripts\run-service.cmd gateway
```

ผล readiness จะแสดงสถานะและเวลาตอบสนองแยกแต่ละ pipeline เพื่อให้ debug ได้โดยไม่ทำให้ระบบทั้งหมด offline เพราะ optional service เพียงตัวเดียว

## Input ที่รองรับ

ทุก image endpoint รองรับทั้ง multipart file และ JSON Base64/Data URL

Multipart:

```cmd
curl -X POST "http://localhost:8080/api/v1/ocr-results?engine=custom" -F "image=@sample.jpg"
```

JSON Base64:

```json
{
  "image": "data:image/png;base64,iVBORw0KGgoAAA..."
}
```

ตัวอย่าง Document Layout:

```cmd
curl -X POST http://localhost:8080/api/v1/document-layouts ^
  -F "image=@sample.jpg" ^
  -F "expand_text_rois=true" ^
  -F "auto_roi_mode=text-line"
```

`auto_roi_mode` รองรับ `text-line`, `layout`, `hybrid`

ตัวอย่าง PaddleOCR parameters:

```cmd
curl -X POST "http://localhost:8080/api/v1/ocr-results?engine=paddle" ^
  -F "image=@sample.jpg" ^
  -F "text_det_unclip_ratio=2" ^
  -F "text_det_thresh=0.25" ^
  -F "text_det_box_thresh=0.6"
```

ตัวอย่าง Table pipeline:

```cmd
curl -X POST http://localhost:8080/api/v1/table-results ^
  -F "image=@table.jpg" ^
  -F "table_mode=auto" ^
  -F "include_ocr=true"
```

`table_mode` รองรับ `auto`, `wired`, `wireless`

ตัวอย่าง SigLIP verification:

```cmd
curl -X POST http://localhost:8080/api/v1/image-verifications ^
  -F "image=@qr.png" ^
  -F "image_category=qr_code"
```

ส่ง categories เองได้ทั้ง JSON body หรือ JSON string ใน multipart:

```json
{
  "image": "data:image/png;base64,...",
  "image_category": "qr_code",
  "categories": [
    {
      "value": "qr_code",
      "label": "QR Code",
      "prompt": "This is a photo of a QR code.",
      "match_threshold": 0.55,
      "margin_threshold": 0.05,
      "enabled": true
    }
  ]
}
```

## Success response

ทุก endpoint ใช้โครงสร้างเดียวกัน:

```json
{
  "data": {
    "predictions": []
  },
  "meta": {
    "request_id": "req_5e5e40b2...",
    "api_version": "v1",
    "service": "text-detection-model",
    "model": "PP-OCRv6_medium_det",
    "duration_ms": 121.4
  }
}
```

ส่ง `X-Request-ID` เองได้ หากไม่ส่งระบบจะสร้าง `req_<uuid>` และคืนใน body/header

## Error response ที่ใช้ debug

```json
{
  "error": {
    "code": "INVALID_IMAGE_BASE64",
    "message": "The image field is not valid Base64.",
    "details": [
      {
        "field": "image",
        "issue": "invalid_base64"
      }
    ],
    "request_id": "req_5e5e40b2...",
    "docs": "http://localhost:8080/docs"
  }
}
```

หลักการ debug:

- Client ใช้ `error.code` ทำ logic ไม่ parse จาก message
- `details` ระบุ field, issue, received value หรือ upstream ที่มีปัญหา
- `request_id` เชื่อม response กับ server log และถูกส่งต่อไปทุก upstream
- `UPSTREAM_MODEL_ERROR` มี upstream status/code/message/request ID
- Production ไม่คืน stack trace; server log เก็บ traceback พร้อม request ID
- ตั้ง `DEBUG_ERRORS=true` ได้เฉพาะ development เพื่อเพิ่ม exception type/reason

Status ที่ใช้บ่อย:

| Status | ตัวอย่าง code |
| ---: | --- |
| 400 | `INVALID_JSON`, `BAD_REQUEST` |
| 413 | `PAYLOAD_TOO_LARGE` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` |
| 422 | `VALIDATION_ERROR`, `INVALID_IMAGE`, `IMAGE_REQUIRED` |
| 429 | `RATE_LIMIT_EXCEEDED` |
| 502 | `UPSTREAM_MODEL_ERROR`, `UPSTREAM_CONTRACT_MISMATCH` |
| 503 | `MODEL_NOT_READY`, `GPU_UNAVAILABLE`, `UPSTREAM_UNAVAILABLE` |
| 504 | `UPSTREAM_TIMEOUT` |

## Rate limit

ค่าเริ่มต้นคือ 120 requests ต่อ 60 วินาทีต่อ client IP:

```env
RATE_LIMIT_REQUESTS=120
RATE_LIMIT_WINDOW_SECONDS=60
MAX_UPLOAD_MB=20
CORS_ORIGINS=http://localhost:3000,https://your-frontend.example.com
```

ตั้ง `RATE_LIMIT_REQUESTS=0` เพื่อปิด limiter ใน development

Response headers:

```text
X-RateLimit-Limit
X-RateLimit-Remaining
X-RateLimit-Reset
Retry-After          # เมื่อเป็น HTTP 429
```

Limiter ในตัว service เป็น in-memory ต่อ process สำหรับป้องกันพื้นฐาน หาก production มีหลาย replica ต้องวาง distributed rate limit ที่ Gateway/Ingress เช่น Redis, NGINX, Kong หรือ API Gateway ของ cloud เพื่อให้ quota รวมทุก replica ถูกต้อง

ตั้ง `TRUST_PROXY_HEADERS=true` เมื่อ API อยู่หลัง trusted reverse proxy เท่านั้น เพื่อใช้ IP จาก `X-Forwarded-For`

## Ports

| Port | Service | Type |
| ---: | --- | --- |
| 8080 | Public API gateway | Gateway |
| 8010 | document-layout | Pipeline |
| 8005 | custom OCR | Pipeline |
| 8006 | PaddleOCR | Pipeline/GPU |
| 8011 | table recognition | Pipeline |
| 8012 | image verification | Pipeline |
| 8001 | PP-DocLayoutV3 | Leaf/GPU |
| 8002 | PP-OCRv5 server det | Leaf/GPU |
| 8003 | PP-OCRv6 medium det | Leaf/GPU |
| 8004 | Thai recognition | Leaf/GPU |
| 8007 | SLANeXt wired | Leaf/GPU |
| 8008 | SLANeXt wireless | Leaf/GPU |
| 8009 | SigLIP | Leaf/GPU |
| 8501 | Streamlit demo | Demo |

Leaf model endpoints:

```text
POST :8001/api/v1/layout-predictions
POST :8002/api/v1/text-detections
POST :8003/api/v1/text-detections
POST :8004/api/v1/text-recognitions
POST :8004/api/v1/text-recognition-batches
POST :8007/api/v1/table-structures
POST :8008/api/v1/table-structures
POST :8009/api/v1/image-classifications
```

`/predict` และ `/health` แบบเก่ายังเก็บเป็น hidden compatibility aliases ใน leaf services ระหว่างย้ายระบบ แต่โค้ดใหม่ควรเรียก `/api/v1/...`

## รันด้วย Docker

ต้องมี NVIDIA driver, Docker Desktop/Engine และ NVIDIA Container Toolkit หรือ WSL2 GPU support

```cmd
cd models
docker compose up --build
```

### สร้างชุด v2 ใหม่โดยไม่แตะ container/image ชุดเก่า

คัดลอก `.env.v2.example` เป็น `.env.v2` แล้วใช้ Compose project name ใหม่:

```cmd
copy .env.v2.example .env.v2
docker compose -p api-service-v2 --env-file .env.v2 up -d --build
```

ชุดใหม่ใช้ image `api-service-model-v2:latest`, network/project `api-service-v2` และพอร์ต `18xxx` จึงรันคู่กับชุดเก่าได้:

```text
Gateway v2: http://localhost:18080/docs
Demo v2:    http://localhost:18501
```

ตรวจเฉพาะชุดใหม่:

```cmd
docker compose -p api-service-v2 --env-file .env.v2 ps
docker compose -p api-service-v2 --env-file .env.v2 logs -f gateway
```

เปิด:

```text
Public Swagger: http://localhost:8080/docs
Demo:           http://localhost:8501
```

ดูสถานะ:

```cmd
docker compose ps
docker compose logs -f gateway
docker compose logs -f text-det-v6 text-rec-th ocr-custom
```

สร้างใหม่หลังแก้ shared code:

```cmd
docker compose build model-image
docker compose up -d --force-recreate
```

## รันบน Windows CMD โดยไม่ใช้ Docker

เตรียม environment:

```cmd
cd models
scripts\setup-local.cmd
```

หรือเลือกติดตั้งเฉพาะกลุ่มเพื่อลดเวลาและพื้นที่:

```cmd
scripts\setup-local.cmd paddle
scripts\setup-local.cmd siglip
scripts\setup-local.cmd api
```

คำสั่งนี้สร้าง environment แยกเพื่อป้องกัน cuDNN DLL conflict บน Windows:

```text
.venv-paddle312  = PaddleOCR/PP-DocLayout/SLANeXt
.venv-siglip312  = PyTorch/Transformers/SigLIP
.venv-api312     = Gateway/Pipelines/Streamlit
```

เปิด CMD แยกหน้าต่างแล้วรัน leaf services ก่อน:

```cmd
scripts\run-service.cmd layout
scripts\run-service.cmd det-v6
scripts\run-service.cmd rec-th
scripts\run-service.cmd table-wired
scripts\run-service.cmd table-wireless
scripts\run-service.cmd siglip
```

จากนั้นเปิด pipeline services:

```cmd
scripts\run-service.cmd ocr-custom
scripts\run-service.cmd ocr-paddle
scripts\run-service.cmd layout-pipeline
scripts\run-service.cmd table-pipeline
scripts\run-service.cmd image-verification
```

สุดท้ายเปิด Gateway และ Demo:

```cmd
scripts\run-service.cmd gateway
scripts\run-demo.cmd
```

## Local weights

```text
weights/
  layout/
  det-v5/
  det-v6/
  rec-th/
  table-wired/
  table-wireless/
  siglip/
```

ถ้า directory ว่าง ระบบจะ resolve/download official model ด้วยชื่อโมเดล หากมีไฟล์ local export ระบบจะใช้ directory ที่กำหนดผ่าน environment

## Tests

```cmd
.venv-api312\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv-api312\Scripts\python.exe -m pytest -q tests
python -m compileall -q shared models pipeline services demo
docker compose config --quiet
```

Tests ครอบคลุม success/error contract, Base64 input, request ID, rate limit และ image-verification threshold/margin

## การเพิ่ม API v2 หรือเปลี่ยนโมเดล

- ห้ามเปลี่ยน schema ของ `/api/v1` แบบ breaking change
- เพิ่ม router/service ใหม่ใต้ `/api/v2`
- ให้ Gateway route v1/v2 ไป pipeline คนละ deployment ได้
- Leaf service เลือก model/weights ผ่าน `*_MODEL_NAME`, `*_MODEL_DIR`, `MODEL_VERSION`
- Pipeline อ้างอิง leaf ด้วย URL จึงสลับ v1/v2 หรือ scale replica โดยไม่แก้ client
- Production ควรใส่ model version หรือ weights checksum ลง `MODEL_VERSION`
