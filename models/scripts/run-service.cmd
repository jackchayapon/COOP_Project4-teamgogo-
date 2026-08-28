@echo off
setlocal EnableExtensions

rem Usage: scripts\run-service.cmd SERVICE
rem Services: layout det-v5 det-v6 rec-th ocr-custom ocr-paddle table-wired table-wireless siglip layout-pipeline table-pipeline image-verification gateway

set "SERVICE=%~1"
set "ROOT=%~dp0.."
cd /d "%ROOT%"

if "%SERVICE%"=="" goto :usage

set "PYTHON=.venv-api312\Scripts\python.exe"
if /I "%SERVICE%"=="layout" set "PYTHON=.venv-paddle312\Scripts\python.exe"
if /I "%SERVICE%"=="det-v5" set "PYTHON=.venv-paddle312\Scripts\python.exe"
if /I "%SERVICE%"=="det-v6" set "PYTHON=.venv-paddle312\Scripts\python.exe"
if /I "%SERVICE%"=="rec-th" set "PYTHON=.venv-paddle312\Scripts\python.exe"
if /I "%SERVICE%"=="ocr-paddle" set "PYTHON=.venv-paddle312\Scripts\python.exe"
if /I "%SERVICE%"=="table-wired" set "PYTHON=.venv-paddle312\Scripts\python.exe"
if /I "%SERVICE%"=="table-wireless" set "PYTHON=.venv-paddle312\Scripts\python.exe"
if /I "%SERVICE%"=="siglip" set "PYTHON=.venv-siglip312\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo [ERROR] Required virtual environment not found: %PYTHON%
  echo Run: scripts\setup-local.cmd
  exit /b 1
)

if "%MODEL_DEVICE%"=="" set "MODEL_DEVICE=gpu:0"
if "%PADDLE_PDX_MODEL_SOURCE%"=="" set "PADDLE_PDX_MODEL_SOURCE=BOS"
if "%RATE_LIMIT_REQUESTS%"=="" set "RATE_LIMIT_REQUESTS=120"
if "%RATE_LIMIT_WINDOW_SECONDS%"=="" set "RATE_LIMIT_WINDOW_SECONDS=60"

if /I "%SERVICE%"=="layout" (
  set "LAYOUT_MODEL_DIR=%CD%\weights\layout"
  %PYTHON% -m uvicorn services.layout.main:app --host 0.0.0.0 --port 8001 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="det-v5" (
  set "DET_MODEL_NAME=PP-OCRv5_server_det"
  set "DET_MODEL_DIR=%CD%\weights\det-v5"
  %PYTHON% -m uvicorn services.text_det.main:app --host 0.0.0.0 --port 8002 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="det-v6" (
  set "DET_MODEL_NAME=PP-OCRv6_medium_det"
  set "DET_MODEL_DIR=%CD%\weights\det-v6"
  %PYTHON% -m uvicorn services.text_det.main:app --host 0.0.0.0 --port 8003 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="rec-th" (
  set "REC_MODEL_NAME=th_PP-OCRv5_mobile_rec"
  set "REC_MODEL_DIR=%CD%\weights\rec-th"
  %PYTHON% -m uvicorn services.text_rec.main:app --host 0.0.0.0 --port 8004 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="ocr-custom" (
  if "%DET_SERVICE_URL%"=="" set "DET_SERVICE_URL=http://127.0.0.1:8003"
  if "%REC_SERVICE_URL%"=="" set "REC_SERVICE_URL=http://127.0.0.1:8004"
  %PYTHON% -m uvicorn services.ocr_pipeline_custom.main:app --host 0.0.0.0 --port 8005 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="ocr-paddle" (
  set "DET_MODEL_NAME=PP-OCRv6_medium_det"
  set "DET_MODEL_DIR=%CD%\weights\det-v6"
  set "REC_MODEL_NAME=th_PP-OCRv5_mobile_rec"
  set "REC_MODEL_DIR=%CD%\weights\rec-th"
  %PYTHON% -m uvicorn services.ocr_pipeline_paddle.main:app --host 0.0.0.0 --port 8006 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="table-wired" (
  set "TABLE_MODEL_NAME=SLANeXt_wired"
  set "TABLE_MODEL_DIR=%CD%\weights\table-wired"
  %PYTHON% -m uvicorn services.table.main:app --host 0.0.0.0 --port 8007 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="table-wireless" (
  set "TABLE_MODEL_NAME=SLANeXt_wireless"
  set "TABLE_MODEL_DIR=%CD%\weights\table-wireless"
  %PYTHON% -m uvicorn services.table.main:app --host 0.0.0.0 --port 8008 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="siglip" (
  if "%SIGLIP_MODEL_NAME%"=="" set "SIGLIP_MODEL_NAME=google/siglip-base-patch16-224"
  set "SIGLIP_MODEL_DIR=%CD%\weights\siglip"
  %PYTHON% -m uvicorn services.siglip.main:app --host 0.0.0.0 --port 8009 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="layout-pipeline" (
  if "%LAYOUT_SERVICE_URL%"=="" set "LAYOUT_SERVICE_URL=http://127.0.0.1:8001"
  if "%DET_SERVICE_URL%"=="" set "DET_SERVICE_URL=http://127.0.0.1:8003"
  %PYTHON% -m uvicorn services.layout_pipeline.main:app --host 0.0.0.0 --port 8010 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="table-pipeline" (
  if "%TABLE_WIRED_SERVICE_URL%"=="" set "TABLE_WIRED_SERVICE_URL=http://127.0.0.1:8007"
  if "%TABLE_WIRELESS_SERVICE_URL%"=="" set "TABLE_WIRELESS_SERVICE_URL=http://127.0.0.1:8008"
  if "%OCR_SERVICE_URL%"=="" set "OCR_SERVICE_URL=http://127.0.0.1:8005"
  %PYTHON% -m uvicorn services.table_pipeline.main:app --host 0.0.0.0 --port 8011 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="image-verification" (
  if "%SIGLIP_SERVICE_URL%"=="" set "SIGLIP_SERVICE_URL=http://127.0.0.1:8009"
  %PYTHON% -m uvicorn services.image_verification_pipeline.main:app --host 0.0.0.0 --port 8012 --workers 1
  goto :eof
)

if /I "%SERVICE%"=="gateway" (
  if "%LAYOUT_PIPELINE_URL%"=="" set "LAYOUT_PIPELINE_URL=http://127.0.0.1:8010"
  if "%OCR_CUSTOM_URL%"=="" set "OCR_CUSTOM_URL=http://127.0.0.1:8005"
  if "%OCR_PADDLE_URL%"=="" set "OCR_PADDLE_URL=http://127.0.0.1:8006"
  if "%TABLE_PIPELINE_URL%"=="" set "TABLE_PIPELINE_URL=http://127.0.0.1:8011"
  if "%IMAGE_VERIFICATION_URL%"=="" set "IMAGE_VERIFICATION_URL=http://127.0.0.1:8012"
  %PYTHON% -m uvicorn services.gateway.main:app --host 0.0.0.0 --port 8080 --workers 1
  goto :eof
)

echo [ERROR] Unknown service: %SERVICE%
:usage
echo Usage: scripts\run-service.cmd ^<layout^|det-v5^|det-v6^|rec-th^|ocr-custom^|ocr-paddle^|table-wired^|table-wireless^|siglip^|layout-pipeline^|table-pipeline^|image-verification^|gateway^>
exit /b 1
