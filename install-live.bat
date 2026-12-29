@echo off
cd /d "%~dp0"
if not exist .venv-live\Scripts\python.exe uv venv --python 3.12 .venv-live || exit /b 1
uv pip install --python .venv -r requirements.txt || exit /b 1
uv pip install --python .venv-live ipykernel matplotlib seaborn "pandas<3" "numpy<2.4" "scikit-learn==1.6.1" || exit /b 1
.venv\Scripts\python.exe -m tools.live_data
