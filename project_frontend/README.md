# Project Frontend

Frontend ของระบบ OCR Template Management ใช้ Next.js + TypeScript สำหรับหน้าผู้ใช้และหน้า Admin โดยเรียก Backend API ที่ `project_backend` เท่านั้น Frontend ไม่เรียก Model Runtime โดยตรง

## ภาพรวมระบบ

```text
Frontend / project_frontend :3000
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

หน้าที่ของ Frontend:

- อัปโหลดเอกสาร
- แสดงหน้าปรับภาพ/crop
- แสดง ROI และ Template ที่ match
- ให้ผู้ใช้เลือก field เพื่อ OCR
- แสดงและแก้ Ground Truth
- Export ผลลัพธ์
- ให้ Admin สร้างและทดสอบ Template

## Current Snapshot

- Framework: Next.js + TypeScript
- Main app: `src/app/page.tsx`
- User workspace: `src/user/components/`
- Admin workspace: `src/admin/`
- Shared ROI editor: `src/shared/workspace/`
- Backend API base ควรชี้ไป `project_backend :8000`
- Frontend ไม่ต้องรู้จัก `DATABASE_URL`
- Frontend ไม่ต้องรู้จัก `MODEL_SERVICE_URL`
- ห้ามใส่ database credential, API key, token หรือ secret ใด ๆ ใน README/frontend source

## Project Structure

```text
project_frontend/
  README.md
  package.json
  src/
    app/
      page.tsx
    user/
      components/
        AdjustZone.tsx
        MatchedTemplateWorkspaceZone.tsx
        GroundTruthEditorZone.tsx
    admin/
      AdminTemplateEditPage.tsx
      AdminTemplateTestPage.tsx
      AdminDetectionLabPage.tsx
      adminApi.ts
      workspace/
    shared/
      workspace/
        WorkspaceCustomEditor.tsx
    types/
      ocr.ts
```

## Architecture

Frontend เรียก Backend API เท่านั้น

```text
Browser
  ↓
Next.js Frontend
  ↓ HTTP
Backend API :8000
  ├── PostgreSQL
  └── Model Runtime :8010
```

เหตุผลที่ Frontend ไม่เรียก Model Runtime โดยตรง:

- Backend เป็นจุดควบคุม business workflow
- Backend จัดการ auth/role/database/template state
- Backend normalize response จาก Model Runtime ให้ตรงกับ UI
- ลดโอกาสรั่วไหลของ internal service URL และ credential

## Model Runtime

Model Runtime อยู่ใน `project_model` ไม่ได้อยู่ใน Frontend และไม่ได้อยู่ใน Backend

Frontend จะเห็นผลลัพธ์จาก Model Runtime ผ่าน Backend API เช่น:

- Layout/Auto ROI
- OCR text
- Table Recognition
- SigLIP Image Verification

ถ้า Model Runtime ใช้งานไม่ได้ Backend จะคืน controlled HTTP 503 ให้ Frontend แสดง error ตาม flow ได้ ห้ามคาดหวังว่า Backend จะ fallback local model

## Backend Setup

ตัวอย่าง setup Backend สำหรับ dev:

```powershell
cd ..\project_backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-backend.txt

$env:DATABASE_URL="postgresql://<USERNAME>:<PASSWORD>@<HOST>/<DATABASE>?sslmode=require"
$env:MODEL_SERVICE_URL="http://127.0.0.1:8010"

uvicorn main:app --host 0.0.0.0 --port 8000
```

สำคัญ:

- ใช้ `requirements-backend.txt`
- ห้ามใช้ `project_backend/requirements.txt` สำหรับ Backend runtime ใหม่
- Backend เป็น remote-only สำหรับ AI inference
- ถ้า `MODEL_SERVICE_URL` ว่าง endpoint ที่ใช้ AI ต้องได้ HTTP 503

## Model Setup

ตัวอย่าง setup Model Runtime สำหรับ dev:

```powershell
cd ..\project_model
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

$env:PADDLE_TABLE_DEVICE="cpu"

uvicorn main:app --host 0.0.0.0 --port 8010
```

ตรวจ Model Runtime:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8010/health
```

## Docker Setup

ตัวอย่าง Docker network:

```powershell
docker network create coop-net
```

ถ้า Backend และ Model อยู่ใน network เดียวกัน ให้ Backend ใช้:

```powershell
$env:MODEL_SERVICE_URL="http://coop-model:8010"
```

ภาพรวม:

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

## Local Development

ลำดับที่แนะนำ:

1. Start PostgreSQL
2. Start Model Runtime (`project_model`)
3. Start Backend (`project_backend`)
4. Start Frontend (`project_frontend`)

Start Frontend:

```powershell
cd project_frontend
npm install
npm run dev
```

เปิด browser:

```text
http://localhost:3000
```

## Environment Variables

Frontend โดยทั่วไปไม่ต้องตั้ง database/model secrets

ถ้าโปรเจกต์มีตัวแปรสำหรับ API base URL ให้ใช้ค่าแบบ public เท่านั้น เช่น:

```powershell
$env:NEXT_PUBLIC_API_BASE_URL="http://127.0.0.1:8000"
```

Backend ใช้:

```powershell
$env:DATABASE_URL="postgresql://<USERNAME>:<PASSWORD>@<HOST>/<DATABASE>?sslmode=require"
$env:MODEL_SERVICE_URL="http://127.0.0.1:8010"
```

Docker network:

```powershell
$env:MODEL_SERVICE_URL="http://coop-model:8010"
```

ห้ามใส่ค่าจริงเหล่านี้ใน README หรือ commit:

- database password จริง
- Neon credential จริง
- API token
- GitHub token
- API key
- Bearer token
- secret ใด ๆ

## User Flow

1. User อัปโหลดเอกสาร
2. `AdjustZone` แสดงภาพและให้ปรับ/crop
3. Frontend เรียก Backend เพื่อ detect Template
4. ถ้าเจอ Template จะแสดง `MatchedTemplateWorkspaceZone`
5. User เลือก ROI/field ที่ต้องการ OCR
6. Backend เรียก Model Runtime และคืนผล OCR
7. `GroundTruthEditorZone` แสดงผลให้ตรวจและแก้
8. User export เป็น Word, Excel, JSON หรือ Images ZIP

## Admin Flow

Admin ใช้ Frontend เพื่อ:

- รับ Template Request จาก User
- สร้าง Template ใหม่
- เพิ่ม Template version
- กำหนด Extraction ROI
- กำหนด Verification ROI
- ทดสอบ Template ก่อน publish
- อัปเดต Template ที่ publish แล้ว

หน้าหลัก:

- `AdminTemplateEditPage.tsx`
- `AdminTemplateTestPage.tsx`
- `AdminDetectionLabPage.tsx`

## ROI Types

Fix ROI:

- ใช้กับข้อมูลที่ตำแหน่งคงที่
- Backend crop ตามพิกัด Template หลัง alignment

Flexible ROI:

- ใช้เป็น Search Boundary
- Backend เรียก Model Runtime เพื่อหา region ย่อย
- UI แสดง ROI ย่อยที่ตรวจพบจริง
- ผู้ใช้เลือก/แก้ชื่อ/จัดลำดับ ROI ย่อยได้

## Auto ROI

Auto ROI ใช้โมเดลใน `project_model` ผ่าน Backend:

- `PP-DocLayoutV3`
- `PP-OCRv5`

Frontend รับเฉพาะผลลัพธ์ที่ Backend normalize แล้ว เช่น:

- type ของ region
- ROI ratio
- confidence
- auto ROI group
- ROI expansion metadata

## OCR Pipeline

```text
Frontend selected ROI
-> Backend /api/ai/process
-> Backend remote-only adapter
-> Model Runtime OCR/Layout/Table/SigLIP
-> Backend response shaping
-> Frontend Ground Truth UI
```

Frontend ไม่ควรผูก logic กับชื่อ model ภายในมากเกินไป ควรใช้ field จาก API response เป็นหลัก

## Table Recognition

Table field อาจมีข้อมูล:

- `text`
- `table_rows`
- `table_structured`
- `table_html`
- `table_debug`

Ground Truth Table Editor ต้องรักษา:

- merged cell
- empty row
- `rowSpan`
- `colSpan`
- `hidden`
- `groundTruth`

## Database

Frontend ไม่เชื่อม PostgreSQL โดยตรง ทุกการอ่าน/เขียนข้อมูลต้องผ่าน Backend API

ตัวอย่าง connection string สำหรับ Backend ต้องใช้ placeholder:

```text
postgresql://<USERNAME>:<PASSWORD>@<HOST>/<DATABASE>?sslmode=require
```

## API endpoints ที่ Frontend ใช้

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
- `POST /template-requests`
- `POST /template-requests/{id}/submit`

Admin Templates:

- `GET /admin/templates`
- `GET /admin/templates/{id}`
- `PUT /admin/templates/{id}`
- `POST /admin/templates/{id}/pages`
- `POST /admin/templates/{id}/fields`
- `POST /admin/templates/{template_id}/confirm-publish`

## Export

Frontend export flow อยู่ใน `GroundTruthEditorZone`

รองรับ:

- Word
- Excel
- JSON
- Images ZIP

Table export:

- `structure`: ส่งออกตามโครงสร้างตาราง
- `key_value`: แปลงตารางเป็น key/value records

## Ground Truth

Ground Truth คือข้อมูลที่ user ตรวจและแก้แล้ว

- Text แก้ข้อความได้
- Table แก้ cell/row/column ได้ตาม UI
- Image ใช้ crop จากเอกสาร
- Export ใช้ Ground Truth เป็น source of truth

## Template Management

Frontend รองรับ Template lifecycle:

- Request
- Draft
- Pre-publish validation
- Publish
- Update version

Template ประกอบด้วย:

- pages
- fields
- extraction ROI
- verification ROI
- layout reference
- matching weights

## Validation / Testing

ตรวจ TypeScript:

```powershell
cd project_frontend
npx tsc --noEmit --pretty false
```

ตรวจ Backend:

```powershell
cd ..\project_backend
python -m unittest discover -s tests
```

ตรวจ Model Runtime:

```powershell
cd ..\project_model
python -m unittest discover -s tests
```

ตรวจ integration แบบง่าย:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health/db
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8010/health
```

## Key Files

- `src/app/page.tsx`: User OCR Studio หลัก
- `src/user/components/AdjustZone.tsx`: ปรับภาพ/crop
- `src/user/components/MatchedTemplateWorkspaceZone.tsx`: workspace หลัง match Template
- `src/user/components/GroundTruthEditorZone.tsx`: Ground Truth และ Export
- `src/shared/workspace/WorkspaceCustomEditor.tsx`: ROI canvas/editor กลาง
- `src/admin/AdminTemplateEditPage.tsx`: สร้าง/แก้ Template
- `src/admin/AdminTemplateTestPage.tsx`: pre-publish validation
- `src/admin/AdminDetectionLabPage.tsx`: detection lab
- `src/admin/adminApi.ts`: API mapper สำหรับ admin/shared flow
- `src/types/ocr.ts`: type หลักของ OCR/ROI/Template

## Known Risks / TODO

- Frontend ควรใช้ API base URL แบบ config เดียวให้ชัด
- `detect-dev` เป็นชื่อ endpoint legacy แต่ยังใช้ใน real flow
- UI ควรแสดง error 503 จาก Model Runtime ให้เข้าใจง่าย
- Table editor ต้องระวังไม่ทำให้ merged cell/empty row หาย
- Admin/user API coupling บางส่วนยังอยู่ใน `adminApi.ts`
- ห้ามเพิ่ม credential จริงลง README, `.env`, source code หรือ commit history
