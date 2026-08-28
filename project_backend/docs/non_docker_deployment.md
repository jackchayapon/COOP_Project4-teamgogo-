# Non-Docker Deployment Notes

These notes describe the final local process shape when Docker is not used.

## Runtime Layout

- Frontend: `project_frontend`
- Backend: `project_backend`
- Model platform: `models`
- Database: Backend-owned PostgreSQL through `DATABASE_URL`

Backend must talk only to the model Gateway. It must not call leaf model
services directly.

```text
Frontend
  -> Backend
  -> MODEL_GATEWAY_URL
  -> Gateway
  -> Pipelines
  -> Models
```

## Backend

```powershell
cd project_backend
venv\Scripts\activate
$env:DATABASE_URL="<DATABASE_URL>"
$env:AUTH_SECRET="<AUTH_SECRET>"
$env:MODEL_GATEWAY_URL="http://127.0.0.1:8080"
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

For local parallel testing, the Gateway may run on a v2 test port:

```powershell
$env:MODEL_GATEWAY_URL="http://127.0.0.1:18080"
python -m uvicorn main:app --host 127.0.0.1 --port 18100
```

## Model Platform

Model source lives in `models/`. Use `models/.env.v2.example` for local v2
port assignments. Leaf model ports are internal to the model platform; Backend
configuration should contain only `MODEL_GATEWAY_URL`.

Default local Gateway:

```powershell
cd models
scripts\run-service.cmd gateway
```

Local parallel test Gateway:

```powershell
cd models
copy .env.v2.example .env.v2.local
# Load the variables in your shell or process manager, then start services on 18xxx ports.
```

## Health

Backend-facing health checks should target the Gateway only:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8080/api/v1/readiness
```

Direct leaf health checks are model-platform operational checks, not Backend
configuration.
