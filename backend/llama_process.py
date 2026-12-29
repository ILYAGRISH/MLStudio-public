"""Lifecycle of the standalone llama-server launched by ML Studio."""
import socket
import subprocess
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field

LOG = Path(__file__).resolve().parents[1] / "storage/llama-server.log"
guard = Lock()
process = None
owner = None


class Launch(BaseModel):
    executable: str = Field(default="", max_length=1024)
    model_file: str = Field(default="", max_length=1024)
    gpu_layers: int = Field(default=20, ge=0, le=999)
    context: int = Field(default=2048, ge=512, le=131072)


def endpoint(profile):
    url = urlsplit(profile.url)
    if profile.provider != "llama-cpp" or url.scheme != "http" or url.path not in ("", "/v1"):
        raise HTTPException(422, "Для запуска llama.cpp укажите локальный HTTP-адрес с путём /v1.")
    return ("127.0.0.1" if url.hostname == "localhost" else url.hostname), url.port


def listening(host, port):
    try:
        with socket.create_connection((host, port), timeout=.3):
            return True
    except OSError:
        return False


def status(profile):
    host, port = endpoint(profile)
    with guard:
        if process is None or process.poll() is not None:
            if listening(host, port):
                return "external"
            return "failed" if process is not None and owner == (profile.id, host, port) else "stopped"
        if owner != (profile.id, host, port):
            return "managed-elsewhere"
        try:
            with httpx.Client(timeout=.5, trust_env=False) as client:
                addr = f"[{host}]" if ":" in host else host
                if client.get(f"http://{addr}:{port}/health").status_code == 200:
                    return "running"
        except httpx.RequestError:
            pass
        return "starting"


def start(profile):
    global process, owner
    host, port = endpoint(profile)
    config = profile.llama_launch
    if config is None or not config.executable.strip() or not config.model_file.strip():
        raise HTTPException(422, "Укажите пути к llama-server.exe и файлу весов GGUF.")
    executable, model = (Path(value.strip().strip('"')).expanduser()
                         for value in (config.executable, config.model_file))
    if not executable.is_absolute() or executable.name.lower() not in ("llama-server.exe", "llama-server") or not executable.is_file():
        raise HTTPException(422, "Не найден исполняемый файл llama-server.exe.")
    try:
        if not model.is_absolute() or not model.is_file():
            raise OSError
        with model.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise OSError
    except OSError:
        raise HTTPException(422, "Укажите существующий файл весов формата GGUF.") from None
    with guard:
        if (process is not None and process.poll() is None) or listening(host, port):
            raise HTTPException(409, "Сервер уже запущен или порт занят.")
        command = [str(executable), "-m", str(model), "--host", host, "--port", str(port),
                   "-c", str(config.context), "-ngl", str(config.gpu_layers), "-np", "1"]
        if profile.model:
            command.extend(["--alias", profile.model])
        try:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with LOG.open("wb") as log:
                process = subprocess.Popen(command, cwd=executable.parent, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            raise HTTPException(503, "Не удалось запустить llama-server.exe.") from None
        owner = (profile.id, host, port)


def stop(profile=None):
    global process, owner
    with guard:
        if profile is not None and owner != (profile.id, *endpoint(profile)):
            raise HTTPException(409, "Этот сервер не был запущен из данного профиля.")
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=8)
        process = owner = None
