@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run install.bat first.
    exit /b 1
)
if not exist .venv-nn\Scripts\python.exe uv venv --python 3.12 .venv-nn || exit /b 1
set "TORCH_BUILD=cu128"
if /I "%~1"=="cpu" set "TORCH_BUILD=cpu"
uv pip install --python .venv-nn --index https://download.pytorch.org/whl/%TORCH_BUILD% "torch==2.9.1+%TORCH_BUILD%" "torchvision==0.24.1+%TORCH_BUILD%" "numpy==2.3.5" "pycocotools==2.0.11" "pillow==13.0.0" || exit /b 1
.venv\Scripts\python.exe -X utf8 -m tools.download_coco11 || exit /b 1
.venv-nn\Scripts\python.exe -X utf8 -c "import torch, torchvision, pycocotools.mask; print('Mask R-CNN:', torchvision.__version__, 'CUDA' if torch.cuda.is_available() else 'CPU')" || exit /b 1
