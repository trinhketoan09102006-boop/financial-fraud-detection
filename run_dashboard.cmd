@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%"
set "PYTHONUTF8=1"
set "PY=%CD%\.venv-final\Scripts\python.exe"
if defined FRAUD_DEMO_FINAL_PYTHON set "PY=%FRAUD_DEMO_FINAL_PYTHON%"
if not exist "%PY%" (
 echo Khong tim thay moi truong .venv-final
 exit /b 1
)
"%PY%" -c "import sklearn,sys; sys.exit(sklearn.__version__ != '1.9.1')" || exit /b 1
"%PY%" -m streamlit run app/streamlit_app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true --browser.gatherUsageStats=false
