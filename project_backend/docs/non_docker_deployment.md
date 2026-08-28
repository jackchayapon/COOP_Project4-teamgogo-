# Non-Docker deployment notes

These notes document the manual runtime shape for servers where Docker is not
available. They are not production service-manager files because the target OS
is still unknown.

## Runtime layout

- Backend venv: install `project_backend/requirements-backend.txt`, run Backend on port `8000`.
- Hut API venv: install `API_Service/requirements.txt` plus the matching PaddlePaddle/PyTorch GPU packages for the server driver/CUDA stack.
- Legacy project_model venv: keep temporarily for rollback and parity comparison on port `8010`.

## Hut service processes

Run each Hut service as a separate process from `API_Service/`:

```powershell
python -m uvicorn services.layout.main:app --host 0.0.0.0 --port 8001
python -m uvicorn services.text_det.main:app --host 0.0.0.0 --port 8002
python -m uvicorn services.text_det.main:app --host 0.0.0.0 --port 8003
python -m uvicorn services.text_rec.main:app --host 0.0.0.0 --port 8004
python -m uvicorn services.ocr_pipeline_custom.main:app --host 0.0.0.0 --port 8005
python -m uvicorn services.ocr_pipeline_paddle.main:app --host 0.0.0.0 --port 8006
python -m uvicorn services.table.main:app --host 0.0.0.0 --port 8007
python -m uvicorn services.table.main:app --host 0.0.0.0 --port 8008
python -m uvicorn services.siglip.main:app --host 0.0.0.0 --port 8009
```

Set the same environment variables that `API_Service/docker-compose.yml`
currently injects before starting each process, including model names, model
directories, and `MODEL_DEVICE`.

## Linux concept

Use a process supervisor such as systemd only after confirming the target Linux
distribution, Python path, GPU driver, CUDA compatibility, and model weight
paths. Keep Hut ports private to the backend host/network when possible.

## Windows Server concept

Use a process supervisor such as NSSM or Windows services only after confirming
the target Windows version, Python path, GPU driver, CUDA compatibility, and
model weight paths. Keep Hut ports private to the backend host/network when
possible.

## Health checklist for real E2E

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8001/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8002/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8003/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8004/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8005/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8006/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8007/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8008/health
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8009/health
```

After all health checks pass, switch Backend to Hut mode:

```powershell
$env:MODEL_API_MODE="hut"
$env:HUT_LAYOUT_URL="http://127.0.0.1:8001"
$env:HUT_TEXT_DET_V5_URL="http://127.0.0.1:8002"
$env:HUT_TEXT_DET_V6_URL="http://127.0.0.1:8003"
$env:HUT_TEXT_REC_URL="http://127.0.0.1:8004"
$env:HUT_TABLE_WIRED_URL="http://127.0.0.1:8007"
$env:HUT_TABLE_WIRELESS_URL="http://127.0.0.1:8008"
$env:HUT_SIGLIP_URL="http://127.0.0.1:8009"
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Rollback does not require reverting code:

```powershell
$env:MODEL_API_MODE="legacy"
$env:MODEL_SERVICE_URL="http://127.0.0.1:8010"
```
