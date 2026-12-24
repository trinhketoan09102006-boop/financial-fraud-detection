@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%"
set "PYTHONUTF8=1"
set "PY=%CD%\.venv-e3\Scripts\python.exe"
if defined FRAUD_DEMO_E3_PYTHON set "PY=%FRAUD_DEMO_E3_PYTHON%"
if not exist "%PY%" (
 echo Khong tim thay moi truong .venv-e3
 exit /b 1
)
"%PY%" -c "import sklearn,sys; sys.exit(sklearn.__version__ != '1.8.0')" || exit /b 1
"%PY%" -m streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8502 --server.headless=true --browser.gatherUsageStats=false
