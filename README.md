# OCR Template Management Project

ระบบนี้เป็นแพลตฟอร์ม OCR Template Management สำหรับอัปโหลดเอกสาร ตรวจจับ Template ที่ตรงกับเอกสาร กำหนด ROI อ่านข้อมูลด้วย OCR/Table Recognition/Image Verification แก้ Ground Truth และ Export ผลลัพธ์ออกเป็นไฟล์ใช้งานต่อได้

## ภาพรวมระบบ

สถาปัตยกรรมปัจจุบันแยก Frontend, Backend, Database และ Model Runtime ออกจากกันชัดเจน

```text
Frontend
  ↓
Backend Docker / project_backend :8000
  ├── PostgreSQL ผ่าน DATABASE_URL
  └── Model Runtime ผ่าน MODEL_SERVICE_URL
        ↓
Model Docker / project_model :8010
  ├── PP-DocLayoutV3
  ├── PP-OCRv5
  ├── SLANeXt wired/wireless
  └── SigLIP
```

Backend เป็น remote-only สำหรับ AI inference: Backend ห้ามโหลด PaddleOCR, PaddlePaddle, Torch, Transformers, SLANeXt หรือ SigLIP เอง ทุกงาน AI ต้องเรียก Model Runtime ผ่าน HTTP เท่านั้น

ถ้า `MODEL_SERVICE_URL` ไม่มีค่า หรือ Model Service ใช้งานไม่ได้:

- Backend ยัง start ได้
- endpoint ที่ไม่ใช้ AI ยังใช้งานได้
- endpoint ที่ใช้ AI ต้องคืน controlled HTTP 503
- ห้าม fallback ไปใช้ local model

## Current Snapshot

- Frontend: `project_frontend` ใช้ Next.js + TypeScript
- Backend: `project_backend` ใช้ FastAPI + PostgreSQL และเป็น gateway ไปหา Model Runtime
- Backend dependency: ใช้ `project_backend/requirements-backend.txt`
- Model Runtime: `project_model` ใช้ FastAPI และโหลดโมเดล AI ทั้งหมด
- Model dependency: ใช้ `project_model/requirements.txt`
- Database: PostgreSQL ผ่าน `DATABASE_URL`
- Model Runtime URL: กำหนดผ่าน `MODEL_SERVICE_URL`
- Runtime entrypoint ปัจจุบัน: `project_model/main.py`
- `project_backend/model_server.py`: ไฟล์เก่า/deprecated ห้ามใช้เป็น runtime ใหม่
- User flow หลัก: Upload -> Adjust -> Detect Template -> OCR fields -> Ground Truth -> Export
- Admin flow หลัก: Request/Manual Create -> Adjust -> Extraction ROI -> Verification ROI -> Pre-Publish/Test/Update

## Project Structure

```text
COOP_Project4-main/
  README.md
  PROJECT_MEMORY.md

  project_frontend/
    README.md
    src/
      app/page.tsx
      user/components/
      admin/
      admin/workspace/
      shared/workspace/
      types/ocr.ts

  project_backend/
    Dockerfile
    .dockerignore
    main.py
    model_server.py              # deprecated
    requirements-backend.txt     # backend runtime dependencies
    requirements.txt             # legacy, ไม่ใช้สำหรับ Backend Docker
    app/
      db.py
      routes.py
      schemas.py
      services.py
      detection_service.py
      layout_analysis_service.py
      layout_signature_service.py
      layout_template_matcher.py
      model_runtime_client.py
      ocr_adapter.py
      ocr_postprocess.py
      paddle_thai_ocr_adapter.py
      table_recognition_v2_adapter.py
      siglip_image_verification_adapter.py
    tests/

  project_model/
    Dockerfile
    main.py                      # current Model Runtime entrypoint
    requirements.txt             # model/runtime dependencies
    app/
      layout_analysis_service.py
      paddle_thai_ocr_adapter.py
      table_recognition_v2_adapter.py
      table_grid_analyzer.py
      siglip_image_verification_adapter.py
      ocr_postprocess.py
      image_verification_defaults.py
    tests/
```

## Architecture

Backend รับผิดชอบ business workflow, database, API contract, template management, ROI orchestration และ response shaping ส่วน Model Runtime รับผิดชอบการโหลดโมเดลและ inference ทั้งหมด

```text
Frontend
  ↓
Backend Docker :8000
  │
  ├── PostgreSQL
  │
  └── HTTP
        ↓
    Model Docker :8010
        ├── PP-DocLayoutV3
        ├── PP-OCRv5
        ├── SLANeXt
        └── SigLIP
```

ถ้า Backend และ Model อยู่ใน Docker network เดียวกัน ให้ตั้ง:

```powershell
$env:MODEL_SERVICE_URL="http://coop-model:8010"
```

## User Flow

1. ผู้ใช้อัปโหลดเอกสารครั้งละ 1 ไฟล์
2. เข้า `AdjustZone` เพื่อตรวจภาพและ crop/ปรับเอกสาร
3. Backend เรียก Template Detection
4. ถ้า `matched=true`
   - โหลด Template bundle
   - แสดง `MatchedTemplateWorkspaceZone`
   - แสดง ROI จาก Template
   - ถ้าเป็น Flexible ROI จะแสดงเฉพาะ ROI ย่อยที่ระบบตรวจพบจริง
5. ผู้ใช้เลือก field ที่ต้องการ OCR
6. Backend ประมวลผลผ่าน `/api/ai/process`
7. แสดงผลใน `GroundTruthEditorZone`
8. ผู้ใช้แก้ Ground Truth ได้
9. Export ผ่านปุ่ม Export เดียว

## Admin Flow

Admin สร้าง Template ได้ 2 ทาง:

- รับ Template Request จาก User
- สร้าง Template เองจากคลัง Template

Flow หลัก:

1. เลือก Create New Template หรือ Add New Version
2. อัปโหลดไฟล์ต้นฉบับ
3. เข้า `AdminRequestDetailPage` หรือ Template creation flow
4. เข้า `AdminTemplateEditPage`
5. ขั้นตอนเตรียม Template:
   - `2.0` ปรับภาพ
   - `2.1` กำหนด Extraction ROI
   - `2.2` กำหนด Verification ROI
   - `2.3` ตั้งค่า Final Score/Matching Weights สำหรับ Template ที่ publish แล้ว
6. Draft Template ไปหน้า Pre-Publish Template Validation
7. Published Template ที่แก้ไขแล้วใช้ปุ่ม Update Template

## ROI Types

### Fix ROI

ใช้กับข้อมูลตำแหน่งคงที่

```text
Template ROI
-> Align/Map document
-> Crop ROI
-> OCR/Table/Image pipeline
-> Field result
```

### Flexible ROI

Flexible ROI เป็น Search Boundary ไม่ใช่กรอบ OCR โดยตรง

```text
Search Boundary
-> Backend เรียก Model Runtime เพื่อหา Layout/Text/Table/Image region
-> Paragraph Grouper รวม line เป็น paragraph ROI
-> OCR ตาม type ของ ROI ย่อย
-> Field result
```

กติกาปัจจุบัน:

- กรอบแม่ Flexible ไม่ถูกนับให้ user กด OCR โดยตรง
- แสดงเฉพาะกรอบย่อยที่ระบบเจอจริง
- ROI ย่อยแก้ชื่อ เลือก/ไม่เลือก และจัดลำดับได้
- Paragraph Grouper ใช้ geometry ไม่ใช้ keyword หรือ OCR text
- ถ้าไม่มั่นใจ ระบบจะ merge line ไว้ก่อนเพื่อลด false split

## Auto ROI

Auto ROI ใช้ `PP-DocLayoutV3` และ `PP-OCRv5` ผ่าน Model Runtime

Backend ทำหน้าที่:

- ส่งภาพไป Model Runtime
- รับ region กลับมา
- normalize/filter response ให้เข้ากับ business flow
- ไม่โหลด PaddleOCR เอง

การกรองสำคัญ:

- กรอง text ROI ที่ซ้อนใน text ROI ใหญ่กว่า
- กรอง text fragment ขนาดเล็กผิดปกติ
- กรอง text ที่อยู่ใน table region
- กรอง image region ที่มี text อยู่ภายใน
- Table ROI มี padding เล็กน้อยเพื่อกันตัดเส้นขอบตาราง

## OCR Pipeline

Text field:

```text
ROI crop
-> Backend OCR adapter
-> Model Runtime TextDetection/OCR
-> Join by reading order
-> Post-process
```

หมายเหตุ: คำว่า fallback ใน OCR pipeline หมายถึง fallback ภายใน workflow/Model Runtime เช่น OCR ทั้ง ROI เมื่อ text box ไม่พอ ไม่ใช่ fallback ไปโหลด local model ใน Backend

Debug บางส่วนที่อาจส่งกลับ:

- `text_detection.box_count`
- `recognized_segment_count`
- `empty_segment_count`
- `detected_text_length`
- `fallback_reason`
- `full_roi_confidence`

## Table Recognition

สำหรับ field type `table` ระบบต้องพยายามคืนข้อมูลตารางเสมอถ้ามี OCR text

Table runtime ownership อยู่ที่ `project_model`:

- SLANeXt inference
- wired/wireless model handling
- table classifier
- cell detection
- OCR fallback สำหรับ table
- OpenCV table geometry
- grid reconstruction
- coordinate reconstruction
- semi-structured table recovery
- `table_grid_analyzer.py`

Backend เหลือเฉพาะ:

- `recognize_table_v2()`
- `TableRecognitionV2UnavailableError`
- response/schema normalization ที่ business caller ต้องใช้

Fallback order ภายใน Model Runtime:

1. SLANeXt / TableRecognitionPipelineV2
2. Semi Table / geometry path เมื่อ SLANeXt ไม่มั่นใจ
3. Geometry Reconstruction
4. OCR-to-Table
5. Raw OCR Geometry Table

Schema กลางที่ต้องรักษา:

- `row`
- `col`
- `rowSpan`
- `colSpan`
- `hidden`
- `bbox`
- `text`
- `ocrText`
- `groundTruth`

## Model Runtime

Model Runtime อยู่ใน `project_model` และใช้ entrypoint:

```powershell
uvicorn main:app --host 0.0.0.0 --port 8010
```

Endpoints สำคัญ:

- `GET /health`
- `POST /runtime/warmup`
- `POST /runtime/layout/analyze`
- `POST /runtime/text/detect`
- `POST /runtime/ocr/recognize`
- `POST /runtime/ocr/recognize-batch`
- `POST /runtime/table/recognize-v2`
- `POST /runtime/siglip/verify-image-category`

โมเดลหลัก:

- `PP-DocLayoutV3`: Layout และ Auto ROI
- `PP-OCRv5_server_det`: Text Detection
- `th_PP-OCRv5_mobile_rec`: Thai OCR
- `SLANeXt_wired`
- `SLANeXt_wireless`
- `SigLIP`: Image Verification

## Backend Setup

ตัวอย่าง local setup สำหรับ Backend:

```powershell
cd project_backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-backend.txt

$env:DATABASE_URL="postgresql://<USERNAME>:<PASSWORD>@<HOST>/<DATABASE>?sslmode=require"
$env:MODEL_SERVICE_URL="http://127.0.0.1:8010"

uvicorn main:app --host 0.0.0.0 --port 8000
```

Backend URL:

```text
http://localhost:8000
```

สำคัญ:

- ห้ามติดตั้ง Backend ด้วย `project_backend/requirements.txt`
- Backend Docker ใช้ `requirements-backend.txt`
- Backend ไม่ควรมี `paddle`, `paddleocr`, `torch`, `transformers` ใน runtime image

## Model Setup

ตัวอย่าง local setup สำหรับ Model Runtime:

```powershell
cd project_model
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

$env:PADDLE_TABLE_DEVICE="cpu"

uvicorn main:app --host 0.0.0.0 --port 8010
```

Model Runtime URL:

```text
http://localhost:8010
```

Warmup:

```powershell
Invoke-WebRequest -UseBasicParsing -Method Post http://127.0.0.1:8010/runtime/warmup
```

## Docker Setup

สร้าง network:

```powershell
docker network create coop-net
```

ตัวอย่าง PostgreSQL:

```powershell
docker run -d `
  --name coop-postgres `
  --network coop-net `
  -e POSTGRES_DB=<DATABASE> `
  -e POSTGRES_USER=<USERNAME> `
  -e POSTGRES_PASSWORD=<PASSWORD> `
  -p 5432:5432 `
  postgres:16
```

Build และ run Model Runtime:

```powershell
cd project_model
docker build -t coop-model .

docker run -d `
  --name coop-model `
  --network coop-net `
  -p 8010:8010 `
  -e PADDLE_TABLE_DEVICE=cpu `
  coop-model
```

Build และ run Backend:

```powershell
cd project_backend
docker build -t coop-backend .

docker run -d `
  --name coop-backend `
  --network coop-net `
  -p 8000:8000 `
  -e DATABASE_URL="postgresql://<USERNAME>:<PASSWORD>@coop-postgres:5432/<DATABASE>" `
  -e MODEL_SERVICE_URL="http://coop-model:8010" `
  coop-backend
```

ตรวจสอบ:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health/db
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8010/health
```

## Local Development

ลำดับที่แนะนำ:

1. Start PostgreSQL
2. Start Model Runtime ที่ `project_model`
3. Start Backend ที่ `project_backend`
4. Start Frontend ที่ `project_frontend`

Frontend:

```powershell
cd project_frontend
npm install
npm run dev
```

เปิด:

```text
http://localhost:3000
```

## Environment Variables

Backend:

| Variable | Required | Description |
| --- | --- | --- |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `MODEL_SERVICE_URL` | Required for AI endpoints | URL ของ Model Runtime เช่น `http://127.0.0.1:8010` หรือ `http://coop-model:8010` |
| `DETECTION_RETRIEVAL_LIMIT` | No | จำนวน candidate ที่ค้นหาเบื้องต้น |
| `DETECTION_FULL_EVAL_LIMIT` | No | จำนวน candidate ที่ประเมินละเอียด |
| `DETECTION_ALIGNMENT_LIMIT` | No | จำนวน candidate ที่ทำ alignment |

Model Runtime:

| Variable | Required | Description |
| --- | --- | --- |
| `PADDLE_TABLE_DEVICE` | No | ค่าแนะนำคือ `cpu` |
| `MODEL_SERVICE_WARMUP` | No | ตั้ง `false` เพื่อข้าม warmup ตอน start |
| `SIGLIP_IMAGE_VERIFICATION_WARMUP` | No | ตั้ง `false` เพื่อข้าม SigLIP warmup |

ตัวอย่าง connection string แบบ placeholder:

```text
postgresql://<USERNAME>:<PASSWORD>@<HOST>/<DATABASE>?sslmode=require
```

ห้าม commit credential จริงลง README หรือ source code

## Database

ระบบใช้ PostgreSQL ผ่าน `DATABASE_URL`

ตารางหลักที่เกี่ยวข้อง:

- `templates`
- `template_pages`
- `template_fields`
- `template_requests`
- `template_request_pages`
- `requested_fields`
- `template_layout_references`
- `embedding_jobs`
- `ocr_jobs`
- `image_verification_categories`

ข้อสังเกต:

- schema โตตาม feature หลายรอบ ทำให้ relationship อ่านยาก
- ควรทำ Data Dictionary/ERD ก่อน refactor database
- ควรทำ migration-safe refactor พร้อม compatibility layer

## Important Backend APIs

Health:

- `GET /health`
- `GET /health/db`

OCR:

- `POST /api/ai/process`
- `GET /api/ai/jobs/{job_id}`

Layout:

- `POST /api/layout/analyze`

Template Detection:

- `POST /api/templates/detect-dev`

Template Requests:

- `GET /template-requests`
- `GET /template-requests/{id}`
- `POST /template-requests`
- `POST /template-requests/{id}/submit`
- `POST /template-requests/{id}/requested-fields`
- `DELETE /admin/template-requests/{request_id}`
- `POST /admin/template-requests/{id}/convert-to-template`

Templates:

- `GET /admin/templates`
- `GET /admin/templates/{id}`
- `PUT /admin/templates/{id}`
- `DELETE /admin/templates/{id}`
- `POST /admin/templates/{id}/pages`
- `PUT /admin/templates/{id}/pages/{pageId}`
- `POST /admin/templates/{id}/fields`
- `PUT /admin/templates/{id}/fields/{fieldId}`
- `DELETE /admin/templates/{id}/fields/{fieldId}`

Publish/Layout Reference:

- `POST /admin/templates/{template_id}/embedding-jobs`
- `GET /admin/templates/{template_id}/embedding-jobs/latest`
- `POST /admin/embedding-jobs/{job_id}/run-dev`
- `POST /admin/templates/{template_id}/confirm-publish`

## Export

Export อยู่ใน popup เดียวใน `GroundTruthEditorZone`

Formats:

- Word
- Excel
- JSON
- Images ZIP

Content:

- Text
- Tables
- Images

Table export modes:

- `structure`: ส่งออกตามโครงสร้างตารางเดิม
- `key_value`: ใช้ resolved multi-level header เป็น key และ data rows เป็น records

Excel:

- สร้างเฉพาะ sheet ของ type ที่มีอยู่จริง
- image field ใส่ภาพจริงใน cell และรักษา aspect ratio

JSON:

- ส่ง text/table ตาม Ground Truth ที่ผู้ใช้แก้แล้ว
- image field ใช้ policy ปัจจุบันตาม export option

## Ground Truth

Ground Truth คือข้อมูลหลัง OCR ที่ผู้ใช้ตรวจและแก้แล้วก่อน export

- Text field แก้ข้อความได้
- Table field ต้องรักษา merged cell, empty row, `rowSpan`, `colSpan`, `hidden`
- Image field ใช้ภาพ crop จริงจากเอกสาร
- Export ใช้ข้อมูล Ground Truth เป็น source of truth

## Template Management

Template ใช้กำหนดวิธีอ่านเอกสารแต่ละประเภท

- Extraction ROI: field ที่ต้องอ่านข้อมูล
- Verification ROI: anchor/field สำหรับยืนยันว่าเอกสารตรง Template
- Layout Reference: signature สำหรับช่วย detect template
- Versioning: รองรับ draft/published/update flow

## Validation / Testing

Frontend:

```powershell
cd project_frontend
npx tsc --noEmit --pretty false
```

Backend syntax:

```powershell
cd project_backend
python -m compileall -q app main.py
```

Backend tests:

```powershell
cd project_backend
python -m unittest discover -s tests
```

Model tests:

```powershell
cd project_model
python -m unittest discover -s tests
```

Backend Docker dependency check:

```powershell
docker run --rm coop-backend python -c "import importlib.util; print({name: importlib.util.find_spec(name) is None for name in ['paddle', 'paddleocr', 'torch', 'transformers']})"
```

Expected:

```text
{'paddle': True, 'paddleocr': True, 'torch': True, 'transformers': True}
```

Model-down behavior:

1. Start Backend โดยตั้ง `MODEL_SERVICE_URL`
2. Stop Model Runtime
3. เรียก endpoint ที่ใช้ AI เช่น `POST /api/layout/analyze`
4. ต้องได้ HTTP 503 และห้าม fallback local

## Key Files

Frontend:

- `src/app/page.tsx`: User OCR Studio, detection flow, export logic
- `src/user/components/AdjustZone.tsx`: image adjust/crop step
- `src/user/components/MatchedTemplateWorkspaceZone.tsx`: matched template ROI workspace
- `src/user/components/GroundTruthEditorZone.tsx`: Ground Truth, table editor, export preview
- `src/shared/workspace/WorkspaceCustomEditor.tsx`: shared ROI canvas/editor
- `src/admin/AdminTemplateEditPage.tsx`: admin 2.0/2.1/2.2/2.3 editor
- `src/admin/AdminTemplateTestPage.tsx`: pre-publish validation
- `src/admin/AdminDetectionLabPage.tsx`: detection lab
- `src/admin/adminApi.ts`: admin/shared API mapper

Backend:

- `main.py`: FastAPI app และ OCR API
- `model_server.py`: deprecated backend runtime entrypoint
- `app/model_runtime_client.py`: HTTP client ไป Model Runtime
- `app/layout_analysis_service.py`: remote-only layout/text detection wrapper
- `app/paddle_thai_ocr_adapter.py`: remote-only Thai OCR wrapper
- `app/table_recognition_v2_adapter.py`: remote-only table recognition wrapper
- `app/siglip_image_verification_adapter.py`: remote-only SigLIP wrapper
- `app/ocr_adapter.py`: OCR ROI orchestration
- `app/services.py`: template/request/admin service layer
- `app/detection_service.py`: template detection pipeline
- `app/db.py`: database bootstrap/schema

Model Runtime:

- `main.py`: FastAPI runtime entrypoint
- `app/layout_analysis_service.py`: PP-DocLayoutV3/TextDetection runtime
- `app/paddle_thai_ocr_adapter.py`: Thai OCR runtime
- `app/table_recognition_v2_adapter.py`: SLANeXt/table runtime
- `app/table_grid_analyzer.py`: OpenCV table geometry helper
- `app/siglip_image_verification_adapter.py`: SigLIP runtime/scoring

## Known Risks / TODO

- `project_backend/requirements.txt` ยังเป็น legacy ควรลบ/retire หลังตรวจว่าไม่มี tool ใดใช้อยู่
- `project_backend/model_server.py` ยังอยู่เพื่อ compatibility แต่เป็น deprecated
- `project_backend/app/table_grid_analyzer.py` ยังอยู่ชั่วคราว ควรตรวจอีกครั้งก่อน cleanup
- Database needs ERD/Data Dictionary และ migration-safe cleanup
- `detect-dev` endpoint name เป็น legacy แม้ยังใช้ใน real flow
- Multi-page template detection ต้องการ regression test เพิ่ม
- Table OCR quality ยังขึ้นกับ ROI, table lines, SLANeXt output และ OCR geometry
- Production auth/role policy ควร review security ก่อน public deployment
