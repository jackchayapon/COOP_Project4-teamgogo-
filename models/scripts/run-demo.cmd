@echo off
setlocal EnableExtensions
set "ROOT=%~dp0.."
cd /d "%ROOT%"

if not exist ".venv-api312\Scripts\python.exe" (
  echo [ERROR] API virtual environment not found. Run scripts\setup-local.cmd first.
  exit /b 1
)

.venv-api312\Scripts\python.exe -m streamlit run demo\app.py --server.address 0.0.0.0 --server.port 8501
