# COOP Project 4 - Document AI Platform

ระบบประมวลผลเอกสารด้วย AI สำหรับ OCR, Document Layout Analysis, Table
Recognition และ Image Verification

ระบบนี้ออกแบบให้ Backend ติดต่อ Model Platform ผ่าน API Gateway เพียงจุดเดียว

```text
Frontend
   |
   v
Backend
   |
   v
project_backend/app/model_runtime_client.py
   |
   v
MODEL_GATEWAY_URL
   |
   v
Model API Gateway
   |
   v
Pipelines
   |-- Layout Pipeline
   |-- OCR Pipeline
   |-- Table Pipeline
   `-- Image Verification Pipeline
          |
          v
       AI Models
```

Backend ไม่ต้องรู้ว่า model แต่ละตัวทำงานอยู่ port ไหน และไม่เรียก model
service โดยตรง

## Project Structure

```text
COOP_Project4-teamgogo-/
|
|-- project_frontend/
|   `-- Frontend application
|
|-- project_backend/
|   |-- app/
|   |-- tests/
|   `-- main.py
|
|-- models/
|   |-- services/
|   |-- pipeline/
|   |-- shared/
|   |-- models/
|   |-- scripts/
|   |-- tests/
|   |-- weights/
|   |-- requirements-api.txt
|   |-- requirements-paddle.txt
|   |-- requirements-siglip.txt
|   |-- Dockerfile
|   `-- docker-compose.yml
|
|-- .env.example
|-- .gitignore
`-- README.md
```

## Frontend

Frontend ติดต่อเฉพาะ Backend API

```text
Frontend
   |
   v
Backend
```

Frontend จะไม่เรียก AI Model หรือ Model Gateway โดยตรง

## Backend

Backend ดูแล:

- Business Logic
- Application API
- PostgreSQL
- OCR jobs
- Data processing
- Model result compatibility

Backend ติดต่อ AI ผ่าน:

```text
MODEL_GATEWAY_URL=http://127.0.0.1:8080
```

ไฟล์หลักที่เป็น boundary ระหว่าง Backend และ Model Platform คือ:

```text
project_backend/app/model_runtime_client.py
```

หน้าที่ของไฟล์นี้:

```text
Gateway Response
      |
      v
Compatibility Adapter
      |
      v
Backend Internal Contract
```

ดังนั้น Business Logic ไม่จำเป็นต้องรู้ format ภายในของ Model Gateway

## Model Platform

Model Platform อยู่ใน:

```text
models/
```

โครงสร้างหลัก:

```text
Gateway
   |
   v
Pipeline Services
   |
   v
Leaf Model Services
```

Gateway เป็น public entry point ของ Model Platform

Base API:

```text
/api/v1
```

## Layout API

```text
POST /api/v1/document-layouts
```

Flow:

```text
Gateway
   |
   v
Layout Pipeline
   |-- PP-DocLayoutV3
   `-- PP-OCRv6 Medium Detection
```

## OCR API

```text
POST /api/v1/ocr-results?engine=custom
```

Flow:

```text
Gateway
   |
   v
OCR Custom Pipeline
   |
   v
PP-OCRv6_medium_det
   |
   v
th_PP-OCRv5_mobile_rec
```

Backend ไม่ต้องเรียก Detection และ Recognition แยกเอง

Auto OCR:

```text
Backend
   |
   v
Gateway OCR
   |
   v
Detection
   |
   v
Recognition
```

Manual ROI OCR:

```text
Backend
   |
   v
Crop ROI
   |
   v
Gateway OCR
   |
   v
OCR Pipeline
```

## Table API

```text
POST /api/v1/table-results
```

Flow:

```text
Gateway
   |
   v
Table Pipeline
   |-- SLANeXt Wired
   |-- SLANeXt Wireless
   `-- OCR Custom Pipeline
```

Table Pipeline สามารถเลือก model ที่เหมาะสมและรวมผล OCR ได้

Backend ทำ compatibility mapping กลับเป็น:

```text
table_html
table_rows
table_structured
table_debug
```

## Image Verification API

```text
POST /api/v1/image-verifications
```

Flow:

```text
Gateway
   |
   v
Image Verification Pipeline
   |
   v
SigLIP
```

Default model:

```text
google/siglip-base-patch16-224
```

Model checkpoint กำหนดด้วย Model Platform environment เช่น:

```text
SIGLIP_MODEL_NAME=google/siglip-base-patch16-224
SIGLIP_MODEL_DIR=<local-model-path>
```

Backend ไม่ต้องรู้ checkpoint path หรือ SigLIP service port

## API Envelope

Success:

```json
{
  "data": {},
  "meta": {
    "request_id": "...",
    "api_version": "v1",
    "service": "...",
    "model": "...",
    "duration_ms": 0
  }
}
```

Error:

```json
{
  "error": {
    "code": "...",
    "message": "...",
    "request_id": "..."
  }
}
```

`request_id` ใช้ trace request ระหว่าง:

```text
Backend -> Gateway -> Pipeline -> Model
```

## Health

Gateway health:

```text
GET /api/v1/health
```

Gateway readiness:

```text
GET /api/v1/readiness
```

Backend ใช้ Gateway เป็น Model Platform health boundary และไม่จำเป็นต้องตรวจ
leaf model services โดยตรง

## Requirements

แนะนำ:

```text
Python 3.12
NVIDIA GPU
NVIDIA Driver
PostgreSQL
```

Local development ที่ทดสอบแล้ว:

```text
Python 3.12
NVIDIA GeForce RTX 4070
PaddlePaddle GPU
PyTorch CUDA
```

## Model Platform Environments

Model Platform แยก environment เป็น 3 ชุด:

```text
.venv-api312
.venv-paddle312
.venv-siglip312
```

API services:

```powershell
python -m venv .venv-api312
.\.venv-api312\Scripts\python.exe -m pip install -r requirements-api.txt
```

Paddle services:

```powershell
python -m venv .venv-paddle312
.\.venv-paddle312\Scripts\python.exe -m pip install -r requirements-paddle.txt
```

ใช้สำหรับ:

```text
Layout
Text Detection
Text Recognition
OCR
Table Recognition
```

SigLIP services:

```powershell
python -m venv .venv-siglip312
.\.venv-siglip312\Scripts\python.exe -m pip install -r requirements-siglip.txt
```

ใช้สำหรับ:

```text
SigLIP
Image Verification
```

`requirements-siglip.txt` รวม:

```text
protobuf==7.36.0
```

ซึ่งจำเป็นสำหรับ SigLIP tokenizer

## Local Test Ports

ไฟล์:

```text
models/.env.v2.example
```

มี port สำหรับทดสอบแบบแยกจาก environment อื่น:

```text
18001  Layout
18002  Text Detection v5
18003  Text Detection v6
18004  Thai Recognition
18005  OCR Custom
18006  OCR Paddle
18007  Table Wired
18008  Table Wireless
18009  SigLIP

18010  Layout Pipeline
18011  Table Pipeline
18012  Image Verification Pipeline

18080  Gateway
```

Backend local test สามารถตั้ง:

```text
MODEL_GATEWAY_URL=http://127.0.0.1:18080
```

## Backend Environment

ตัวอย่าง Backend environment:

```text
DATABASE_URL=postgresql://...
AUTH_SECRET=...
MODEL_GATEWAY_URL=http://127.0.0.1:8080
```

Run Backend:

```powershell
cd project_backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Backend Tests

```powershell
cd project_backend
python -m pytest -s
```

Gateway migration regression ล่าสุด:

```text
82 passed
4 skipped
```

หมายเหตุ: ใน local environment บางเครื่อง `pytest -q` อาจเจอ stdout capture
issue จึงสามารถใช้:

```powershell
python -m pytest -s
```

## Validation Matrix

ระบบได้รับการทดสอบจริงผ่าน Gateway แล้ว:

```text
Layout              PASS
OCR                 PASS
Manual ROI OCR      PASS
Table Recognition   PASS
Image Verification  PASS
Error Handling 503  PASS
```

Validated architecture:

```text
Backend
   |
   v
Gateway
   |
   v
Pipeline
   |
   v
GPU Model
```

Backend ไม่เรียก leaf model ports โดยตรง

## Model Weights Policy

Model weights ไม่ถูกเก็บใน Git repository

ตัวอย่าง runtime artifacts ที่ต้องไม่ commit:

```text
Hugging Face cache
PaddleX model cache
model.safetensors
large model binaries
virtual environments
runtime logs
temporary fixtures
```

`models/weights/` ใช้สำหรับโครงสร้าง placeholder หรือ local runtime weights
เท่านั้น

## Database Ownership

PostgreSQL เป็น responsibility ของ Backend

```text
Backend
   |
   v
PostgreSQL
```

Model Gateway, Pipeline และ Model Services ไม่มีหน้าที่แก้ไข Business Database
โดยตรง

## Summary

หลักสำคัญของ project นี้:

- Backend ติดต่อ Model Platform ผ่าน Gateway จุดเดียว
- Frontend ไม่ติดต่อ Model โดยตรง
- Model orchestration อยู่ใน Pipeline
- Leaf services รับผิดชอบ inference
- Backend เป็นเจ้าของ Business Logic และ Database
- API ใช้ `/api/v1`
- Standard success/error response
- ใช้ `request_id` สำหรับ tracing
- Model weights ไม่เก็บใน Git
- สามารถเปลี่ยน model ภายใน Model Platform ได้โดยไม่ต้องแก้ Backend contract
