"""L15: API обучения с подкреплением в Gymnasium CartPole-v1.

Модуль не импортирует torch и gymnasium: обучение, оценка и replay идут в
отдельном процессе .venv-nn (backend/rl_worker.py) через общую блокировку
neural.state().guard / neural.state().inference.

Маршруты (полные пути, без префикса):
  GET  /api/reinforcement/cartpole
       -> {ready, reason, runs, busy}
  POST /api/reinforcement/cartpole/train
       {algorithm: "dqn"|"cem", episodes: 10..300, seed: 0..1000000,
        device: "auto"|"cpu"|"cuda"} (по умолчанию device="cpu")
       -> запуск из истории neural (отмена — POST /api/neural/{id}/cancel)
  POST /api/reinforcement/cartpole/{id}/replay
       {seed: 0..1000000, random: bool}
       -> {frames: [[x, x_dot, theta, theta_dot], ...],
           reward, terminated, truncated}

Продолжение и финальный тест для этих запусков отключены в neural.py (HTTP 409).
"""
import json
import subprocess
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import neural

router = APIRouter()
ARCHITECTURE = "rl_cartpole"
REPLAY_TIMEOUT = 45


class TrainRequest(BaseModel):
    algorithm: Literal["dqn", "cem"]
    episodes: int = Field(ge=10, le=300)
    seed: int = Field(default=42, ge=0, le=1_000_000)
    device: Literal["auto", "cpu", "cuda"] = "cpu"


class ReplayRequest(BaseModel):
    seed: int = Field(ge=0, le=1_000_000)
    random: bool = False


@router.get("/api/reinforcement/cartpole")
def cartpole_runs():
    return neural.lab_state(ARCHITECTURE)


@router.post("/api/reinforcement/cartpole/train")
def train_cartpole(request: TrainRequest):
    return neural.state().submit(dict(architecture=ARCHITECTURE, **request.model_dump()))


@router.post("/api/reinforcement/cartpole/{key}/replay")
def replay_cartpole(key: str, request: ReplayRequest):
    store = neural.state()
    with store.guard:
        run = store.get(key)
        if run["config"].get("architecture") != ARCHITECTURE:
            raise HTTPException(409, "Это задание не относится к обучению с подкреплением.")
        if not run["checkpoint"]:
            raise HTTPException(
                409, "Нет контрольной точки. Дождитесь первой оценки политики или завершите обучение.")
        ready, reason = store.readiness(ARCHITECTURE)
        if not ready:
            raise HTTPException(409, reason)
        if store.busy():
            raise HTTPException(409, "Дождитесь завершения текущего запуска нейросети.")
        store.inference = key
    try:
        process = subprocess.run(
            [str(store.python), "-X", "utf8", "-m", "backend.rl_worker",
             str(store.folder(key)), "--replay"],
            cwd=store.root,
            input=request.model_dump_json().encode("utf8"),
            capture_output=True,
            timeout=REPLAY_TIMEOUT,
        )
        if process.returncode:
            tail = process.stderr.decode("utf8", "replace").strip().splitlines()
            detail = tail[-1][-300:] if tail else "проверьте .venv-nn и контрольную точку."
            raise HTTPException(409, "Не удалось воспроизвести политику: " + detail)
        data = json.loads(process.stdout)
        if not (
            isinstance(data, dict)
            and isinstance(data.get("frames"), list) and data["frames"]
            and all(isinstance(frame, list) and len(frame) == 4
                    and all(isinstance(value, (int, float))
                            and not isinstance(value, bool) for value in frame)
                    for frame in data["frames"])
            and isinstance(data.get("reward"), (int, float))
            and not isinstance(data.get("reward"), bool)
            and isinstance(data.get("terminated"), bool)
            and isinstance(data.get("truncated"), bool)
        ):
            raise ValueError("Ответ вычислителя неполный.")
        return {name: data[name] for name in ("frames", "reward", "terminated", "truncated")}
    except HTTPException:
        raise
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Воспроизведение не завершилось вовремя.") from exc
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise HTTPException(
            409, "Ошибка воспроизведения. Проверьте .venv-nn и контрольную точку.") from exc
    finally:
        with store.guard:
            store.inference = None
