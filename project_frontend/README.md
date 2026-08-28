# Project Frontend

Frontend ของระบบ OCR Template Management ใช้ Next.js และ TypeScript สำหรับ
หน้าผู้ใช้และหน้า Admin

## Architecture

Frontend เรียก Backend API เท่านั้น

```text
Browser
  -> Next.js Frontend
  -> Backend API
  -> Model Gateway
  -> Model Platform
```

Frontend ไม่ต้องรู้จัก:

- `DATABASE_URL`
- `MODEL_GATEWAY_URL`
- model service ports
- model checkpoint paths
- internal pipeline URLs

Backend เป็นผู้ควบคุม business workflow, template state, database access และ
response shape ที่ UI ใช้งาน

## Development

```powershell
cd project_frontend
npm install
npm run dev
```

เปิดใช้งานที่:

```text
http://localhost:3000
```

ถ้ามี public API base URL ให้ใช้เฉพาะ Backend endpoint:

```powershell
$env:NEXT_PUBLIC_API_BASE_URL="http://127.0.0.1:8000"
```

ห้ามใส่ database credentials, secret, model checkpoint path หรือ internal model
service URL ใน frontend source หรือ frontend docs
