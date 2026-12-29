@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run install.bat first.
    exit /b 1
)
if not exist ".venv-nn\Scripts\python.exe" uv venv --python 3.12 .venv-nn || exit /b 1
".venv-nn\Scripts\python.exe" -c "import torch, numpy" >nul 2>&1
if errorlevel 1 call :torch %1
if errorlevel 1 exit /b 1
".venv-nn\Scripts\python.exe" -c "import gymnasium; assert gymnasium.__version__ == '1.4.0'" >nul 2>&1
if errorlevel 1 uv pip install --python .venv-nn -r requirements-rl.txt || exit /b 1
".venv-nn\Scripts\python.exe" -X utf8 -c "import gymnasium as gym, torch; assert gym.__version__ == '1.4.0', gym.__version__; env = gym.make('CartPole-v1'); obs, info = env.reset(seed=42); assert len(obs) == 4; env.close(); print('Gymnasium', gym.__version__, 'CartPole-v1 OK; PyTorch', torch.__version__, 'CUDA' if torch.cuda.is_available() else 'CPU')" || exit /b 1
exit /b 0

:torch
set "TORCH_BUILD=cu128"
if /I "%~1"=="cpu" set "TORCH_BUILD=cpu"
uv pip install --python .venv-nn --index https://download.pytorch.org/whl/%TORCH_BUILD% "torch==2.9.1+%TORCH_BUILD%" "numpy==2.3.5"
exit /b %errorlevel%
