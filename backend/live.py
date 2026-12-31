"""One active local lecture kernel. All ZMQ operations run on the same thread."""
import base64
import importlib
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Full, Queue
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from pydantic import BaseModel, ConfigDict, Field

from tools import live_assets
from . import l13_ddpm, live_course, live_l02, live_l03, live_setup
from .live_explanations import explain_cell

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-live"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
LIVENESS_INTERVAL = 2.0
L06_INDEX = 5
L06_WEIGHT_ACTIONS = frozenset({"weights:reserve", "weights:train"})


class CourseAdapter:
    """Adapter backed by backend/live_course.py for lectures other than L02/L03."""

    def __init__(self, index):
        self.INDEX = index

    def sources(self):
        return live_course.lecture_cells(self.INDEX)["codes"]

    def prepare(self, work: Path):
        return live_course.prepare(self.INDEX, work)


LECTURES = {index: CourseAdapter(index) for index in range(15)}
LECTURES[1] = live_l02
LECTURES[2] = live_l03
INSTALLERS = {
    0: "install-live-roll.bat",
    1: "install-live.bat",
    2: "install-live-l03.bat",
    **{index: "install-live-roll.bat" for index in range(3, 15)},
}
TIMEOUTS = {index: 1800 for index in range(15)}
TIMEOUTS[1] = 90
router = APIRouter(prefix="/api/live")
pool = ThreadPoolExecutor(1)
lock = threading.Lock()
run_cond = threading.Condition()
setup_job_lock = threading.Lock()
setup_job = None
manager = client = None
active_index = None
current_run = None
run_seq = 0


def installed():
    python = ENV / "Scripts/python.exe"
    kernels = ENV / "share/jupyter/kernels"
    spec = kernels.is_dir() and any(kernels.glob("*/kernel.json"))
    return python.is_file() and bool(spec)


def _asset_names(index):
    try:
        resources = live_assets.CATALOG.get(f"L{index + 1:02d}", {})
        names = {
            res.name
            for res in resources.values()
            if getattr(res, "manual", None) is None
            and getattr(res, "url", None)
            and isinstance(getattr(res, "name", None), str)
        }
        return sorted(names)
    except Exception:
        return []


def _l06_float_or_none(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _normalize_l06_status(raw):
    if not isinstance(raw, dict):
        return None
    return {
        "reserve_available": raw.get("reserve_available") is True,
        "reserve_ready": raw.get("reserve_ready") is True,
        "reserve_accuracy": _l06_float_or_none(raw.get("reserve_accuracy")),
        "trained_file": (raw.get("trained_file")
                         if isinstance(raw.get("trained_file"), str) and raw.get("trained_file")
                         else None),
        "trained_accuracy": _l06_float_or_none(raw.get("trained_accuracy")),
        "dataset_ready": raw.get("dataset_ready") is True,
    }


def _l06_status():
    try:
        module = _weights_actions()
        raw = module.status(Path(ROOT))
    except Exception:
        return None
    return _normalize_l06_status(raw)


def _setup_state(index):
    try:
        raw = live_setup.lecture_setup(index, root=ROOT, env=ENV)
    except Exception:
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    packages = raw.get("packages", [])
    files = raw.get("files", [])
    packages = [item for item in packages if isinstance(item, str)] if isinstance(packages, list) else []
    files = [item for item in files if isinstance(item, str)] if isinstance(files, list) else []
    state = {"packages": packages, "files": files, "assets": _asset_names(index)}
    if index == L06_INDEX:
        l06 = _l06_status()
        if l06 is not None:
            state["l06"] = l06
    return state


def _replace_setup_job(job):
    global setup_job
    with setup_job_lock:
        setup_job = job


def _job_snapshot():
    with setup_job_lock:
        return dict(setup_job) if setup_job is not None else None


def _setup_response(index):
    job = _job_snapshot()
    installed_state = installed()
    setup_state = _setup_state(index)
    return dict(installed=installed_state, setup=setup_state, job=job)


def _setup_actions():
    from . import live_setup_actions
    return live_setup_actions


def _weights_actions():
    return importlib.import_module(f"{__package__}.l06_weights")


def _materials_actions():
    return importlib.import_module(f"{__package__}.live_materials")


def _cifar10_actions():
    return importlib.import_module(f"{__package__}.cifar10_python")


def _materials_response(index):
    try:
        module = _materials_actions()
        raw = module.materials(index, Path(ROOT))
    except Exception:
        return {"github": [], "release": None}
    if not isinstance(raw, dict):
        return {"github": [], "release": None}
    github = raw.get("github")
    if not isinstance(github, list):
        github = []
    return {"github": github, "release": raw.get("release")}


def _safe_job_text(value, fallback):
    if not isinstance(value, str):
        return fallback
    text = re.sub(r"\x1b\[[0-9;]*m", "", value).strip()
    if not text:
        return fallback
    return text[:500]


def _run_setup_job(job, index, action, actions):
    try:
        state = "done"
        try:
            message = _safe_job_text(actions.perform(index, action), "Готово.")
        except Exception as exc:
            state = "error"
            error_type = getattr(actions, "SetupError", None)
            if error_type is not None and isinstance(exc, error_type):
                message = _safe_job_text(str(exc), "Не удалось выполнить подготовку.")
            else:
                message = "Не удалось выполнить подготовку."
        except BaseException:
            state = "error"
            message = "Не удалось выполнить подготовку."
        with setup_job_lock:
            job["state"] = state
            job["message"] = message
    finally:
        try:
            lock.release()
        except RuntimeError:
            pass


def _safe_progress_text(value):
    text = _safe_job_text(value, "")
    if not text:
        return ""
    text = re.sub(r"[\x00-\x1f\x7f\s]+", " ", text).strip()
    return text[:500]


def _run_weights_job(job, index, action, module):
    def progress(value):
        text = _safe_progress_text(value)
        if not text:
            return
        with setup_job_lock:
            if setup_job is job and job.get("state") == "running":
                job["message"] = text

    try:
        state = "done"
        try:
            result = module.perform(Path(ROOT), action, progress)
            message = _safe_job_text(result, "Готово.")
        except Exception as exc:
            state = "error"
            error_type = getattr(module, "WeightsError", None)
            if isinstance(error_type, type) and isinstance(exc, error_type):
                message = _safe_job_text(str(exc), "Не удалось подготовить веса.")
            else:
                message = "Не удалось выполнить подготовку."
        except BaseException:
            state = "error"
            message = "Не удалось выполнить подготовку."
        with setup_job_lock:
            job["state"] = state
            job["message"] = message
    finally:
        try:
            lock.release()
        except RuntimeError:
            pass


def _run_materials_job(job, index, action, module):
    def progress(value):
        text = _safe_progress_text(value)
        if not text:
            return
        with setup_job_lock:
            if setup_job is job and job.get("state") == "running":
                job["message"] = text

    try:
        state = "done"
        try:
            result = module.perform(Path(ROOT), index, action, progress)
            message = _safe_job_text(result, "Готово.")
        except Exception as exc:
            state = "error"
            error_type = getattr(module, "MaterialsError", None)
            if isinstance(error_type, type) and isinstance(exc, error_type):
                message = _safe_job_text(str(exc), "Не удалось подготовить материал.")
            else:
                message = "Не удалось выполнить подготовку."
        except BaseException:
            state = "error"
            message = "Не удалось выполнить подготовку."
        with setup_job_lock:
            job["state"] = state
            job["message"] = message
    finally:
        try:
            lock.release()
        except RuntimeError:
            pass


def _run_cifar10_job(job, index, action, module):
    def progress(value):
        text = _safe_progress_text(value)
        if not text:
            return
        with setup_job_lock:
            if setup_job is job and job.get("state") == "running":
                job["message"] = text

    try:
        state = "done"
        try:
            result = module.perform(Path(ROOT), index, action, progress)
            message = _safe_job_text(result, "Готово.")
        except Exception as exc:
            state = "error"
            error_type = getattr(module, "Cifar10Error", None)
            if isinstance(error_type, type) and isinstance(exc, error_type):
                message = _safe_job_text(str(exc), "Не удалось подготовить CIFAR-10 Python.")
            else:
                message = "Не удалось выполнить подготовку."
        except BaseException:
            state = "error"
            message = "Не удалось выполнить подготовку."
        with setup_job_lock:
            job["state"] = state
            job["message"] = message
    finally:
        try:
            lock.release()
        except RuntimeError:
            pass


def _run_cifar10_upload_job(job, index, action, module, archive_path):
    def progress(value):
        text = _safe_progress_text(value)
        if not text:
            return
        with setup_job_lock:
            if setup_job is job and job.get("state") == "running":
                job["message"] = text

    try:
        state = "done"
        try:
            result = module.perform_upload(Path(ROOT), index, action, archive_path, progress)
            message = _safe_job_text(result, "Готово.")
        except Exception as exc:
            state = "error"
            error_type = getattr(module, "Cifar10Error", None)
            if isinstance(error_type, type) and isinstance(exc, error_type):
                message = _safe_job_text(str(exc), "Не удалось подготовить CIFAR-10 Python.")
            else:
                message = "Не удалось выполнить подготовку."
        except BaseException:
            state = "error"
            message = "Не удалось выполнить подготовку."
        with setup_job_lock:
            job["state"] = state
            job["message"] = message
    finally:
        try:
            lock.release()
        except RuntimeError:
            pass


def _hostname(header):
    value = (header or "").strip().lower()
    if not value:
        return None
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end > 0 else None
    if value.count(":") > 1:
        return value
    return value.split(":", 1)[0]


def _check_host(request: Request):
    if _hostname(request.headers.get("host")) not in LOCAL_HOSTS:
        raise HTTPException(403, "Доступ разрешён только с этого компьютера.")


def _origin_ok(request: Request):
    origin = request.headers.get("origin")
    if not origin:
        return False
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or parsed.hostname not in LOCAL_HOSTS:
        return False
    return origin.rstrip("/") == str(request.base_url).rstrip("/")


def _check_write(request: Request):
    _check_host(request)
    if not _origin_ok(request) or request.headers.get("x-mlstudio") != "live":
        raise HTTPException(403, "Запускайте ячейки из ML Studio.")


def close():
    global manager, client, active_index
    if client:
        client.stop_channels()
        client = None
    if manager and manager.has_kernel:
        manager.shutdown_kernel(now=True)
    manager = None
    active_index = None


def _cancelled_requested(state):
    with run_cond:
        return state["signals"] > state["sent"]


def start(index, work=None, cancelled=None):
    global manager, client, active_index
    if not installed():
        raise RuntimeError(f"Ядро не установлено. Запустите {INSTALLERS[index]}.")
    if cancelled and cancelled():
        return False
    work = Path(work) if work is not None else ROOT / "storage/live" / f"L{index + 1:02d}"
    work.mkdir(parents=True, exist_ok=True)
    LECTURES[index].prepare(work)
    if cancelled and cancelled():
        return False
    specs = KernelSpecManager(kernel_dirs=[str(ENV / "share/jupyter/kernels")],
                              ensure_native_kernel=False)
    manager = KernelManager(kernel_spec_manager=specs)
    manager.kernel_spec.argv[0] = str(ENV / "Scripts/python.exe")
    manager.start_kernel(cwd=str(work))
    if cancelled and cancelled():
        close()
        return False
    client = manager.blocking_client()
    client.start_channels()
    if cancelled and cancelled():
        close()
        return False
    client.wait_for_ready(timeout=30)
    if cancelled and cancelled():
        close()
        return False
    client.execute_interactive("%matplotlib inline", timeout=45, silent=True)
    if cancelled and cancelled():
        close()
        return False
    active_index = index
    return True


def _collector(notify=None):
    outputs = []
    budget = 5_000_000

    def collect(msg):
        nonlocal budget
        kind, body = msg["msg_type"], msg["content"]
        if notify and kind == "stream":
            notify(str(body.get("text", ""))[-4000:])
        if kind == "clear_output":
            outputs.clear()
            return
        if kind not in ("stream", "display_data", "execute_result", "error"):
            return
        if budget <= 0:
            return
        data = body.get("data") or {}
        image = mime = None
        for name in ("image/png", "image/jpeg", "image/jpg", "image/svg+xml"):
            if data.get(name):
                raw = data[name]
                if isinstance(raw, (list, tuple)):
                    raw = "".join(raw)
                if name == "image/svg+xml":
                    if isinstance(raw, str):
                        raw = raw.encode("utf-8")
                    image = base64.b64encode(raw).decode("ascii")
                    mime = "image/svg+xml"
                else:
                    if isinstance(raw, bytes):
                        raw = raw.decode("ascii")
                    image = raw
                    mime = "image/jpeg" if name in ("image/jpeg", "image/jpg") else "image/png"
                break
        if kind == "error":
            traceback = body.get("traceback") or []
            text = re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(traceback))
        elif kind == "stream":
            text = body.get("text", "")
        else:
            text = data.get("text/plain", "")
        if isinstance(text, list):
            text = "".join(text)
        if not (image or text):
            return
        budget -= len(image or text)
        if budget < 0 or len(outputs) >= 2000:
            outputs.append(dict(text="Вывод сокращён."))
            budget = 0
        elif image:
            outputs.append(dict(image=image, mime=mime))
        else:
            outputs.append(dict(text=text, stderr=(kind == "error" or body.get("name") == "stderr")))

    return outputs, collect


def _cancelled_result():
    return dict(outputs=[dict(text="KeyboardInterrupt: выполнение отменено.",
                              stderr=True)], count=0, ok=False)


def _begin_run(index):
    global current_run, run_seq
    with run_cond:
        if current_run is not None:
            raise RuntimeError("Ядро уже выполняет ячейку.")
        run_seq += 1
        state = {"id": run_seq, "index": index, "signals": 0, "sent": 0, "done": False}
        current_run = state
        return state


def _end_run(state):
    global current_run
    with run_cond:
        if current_run is state:
            current_run = None
        state["done"] = True
        run_cond.notify_all()


def _execute_loop(code, index, state, notify=None):
    outputs, collect = _collector(notify)
    started = idle = False
    reply = None
    deadline = time.monotonic() + TIMEOUTS[index]
    last_activity = time.monotonic()
    with run_cond:
        if state["signals"] > state["sent"]:
            return None
        msg_id = client.execute(code, silent=False, store_history=True,
                                allow_stdin=False, stop_on_error=True)
    while True:
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("Timeout waiting for output")
        if started and not idle and reply is None:
            send_interrupt = False
            with run_cond:
                if state["sent"] < state["signals"]:
                    state["sent"] = state["signals"]
                    send_interrupt = True
            if send_interrupt:
                manager.interrupt_kernel()
        try:
            msg = client.get_iopub_msg(timeout=min(0.05, deadline - now))
        except Empty:
            msg = None
        got = False
        if msg is not None and msg.get("parent_header", {}).get("msg_id") == msg_id:
            got = True
            last_activity = time.monotonic()
            kind = msg.get("msg_type")
            content = msg.get("content") or {}
            if kind == "status":
                if content.get("execution_state") == "busy":
                    started = True
                elif content.get("execution_state") == "idle":
                    idle = True
            elif kind == "execute_input":
                started = True
            else:
                collect(msg)
        while reply is None:
            try:
                candidate = client.get_shell_msg(timeout=0)
            except Empty:
                break
            if candidate.get("parent_header", {}).get("msg_id") == msg_id:
                reply = candidate
                got = True
                last_activity = time.monotonic()
        if idle and reply is not None:
            break
        if not got and time.monotonic() - last_activity >= LIVENESS_INTERVAL:
            alive = getattr(manager, "is_alive", None)
            if callable(alive) and not alive():
                raise RuntimeError("Ядро остановлено.")
            last_activity = time.monotonic()
    content = reply.get("content") or {}
    return dict(outputs=outputs, count=content.get("execution_count"),
                ok=content.get("status") == "ok")


def execute(code, index=1, notify=None):
    global client
    state = _begin_run(index)
    try:
        if client and active_index != index:
            close()
        if not client:
            if not start(index, cancelled=lambda: _cancelled_requested(state)):
                return _cancelled_result()
        result = _execute_loop(code, index, state, notify)
        if result is None:
            close()
            return _cancelled_result()
        return result
    finally:
        _end_run(state)


@router.get("/cells")
def cells(request: Request):
    _check_host(request)
    return live_l02.sources()


@router.get("/{index}/cells")
def lecture_cells(request: Request, index: int):
    adapter = LECTURES.get(index)
    if adapter is None:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_host(request)
    if index in (1, 2):
        codes = adapter.sources()
        explanations = {
            key: explain_cell(source, adapter.EXPLANATIONS.get(key, {}))
            for key, source in codes.items()
        }
        notes = adapter.NOTES
    else:
        payload = live_course.lecture_cells(index)
        codes = payload["codes"]
        notes = payload.get("notes", {})
        explanations = payload.get("explanations", {})
    payload = dict(codes=codes, notes=notes, explanations=explanations,
                   installed=installed(), installer=INSTALLERS[index],
                   setup=_setup_state(index))
    if index == 4:
        builder = getattr(live_course, "l05_templates", None)
        if callable(builder):
            try:
                templates = builder(codes, root=ROOT)
            except Exception:
                templates = None
            if isinstance(templates, dict):
                payload["l05_templates"] = templates
    if index == 12:
        try:
            templates = l13_ddpm.templates(codes)
        except Exception:
            templates = None
        try:
            status = l13_ddpm.status(ROOT)
        except Exception:
            status = {"available": False, "reserve_ready": False,
                      "reason": "Учебный аналог ML Studio L13 недоступен."}
        payload["l13_ddpm"] = {"status": status, "templates": templates}
    return payload


@router.get("/12/ddpm-analog")
def l13_ddpm_analog(request: Request):
    _check_host(request)
    return l13_ddpm.status(ROOT)


@router.get("/12/ddpm-analog/sample")
def l13_ddpm_sample(request: Request):
    _check_host(request)
    try:
        data = l13_ddpm.sample_bytes(ROOT)
    except Exception as exc:
        raise HTTPException(404, str(exc)) from None
    return Response(content=data, media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@router.get("/12/ddpm-analog/series")
def l13_ddpm_series(request: Request):
    _check_host(request)
    try:
        return l13_ddpm.series_payload(ROOT)
    except Exception as exc:
        raise HTTPException(404, str(exc)) from None


class SetupAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: str = Field(min_length=1, max_length=128)


@router.get("/{index}/materials")
def lecture_materials(request: Request, index: int):
    if index not in LECTURES:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_host(request)
    return _materials_response(index)


@router.get("/{index}/cifar10-python")
def cifar10_python_status(request: Request, index: int):
    if index not in LECTURES:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_host(request)
    try:
        module = _cifar10_actions()
    except Exception:
        raise HTTPException(503, "Подготовка CIFAR-10 Python недоступна.") from None
    if index not in getattr(module, "LECTURE_INDEX", {}):
        raise HTTPException(404, "CIFAR-10 Python не используется в этой лекции.")
    try:
        return module.status(index, Path(ROOT))
    except Exception as exc:
        error_type = getattr(module, "Cifar10Error", None)
        if isinstance(error_type, type) and isinstance(exc, error_type):
            raise HTTPException(400, str(exc)) from None
        raise HTTPException(503, "Не удалось получить состояние CIFAR-10 Python.") from None


@router.post("/{index}/cifar10-python/upload")
async def cifar10_python_upload(request: Request, index: int, scope: str = "current"):
    if index not in LECTURES:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_write(request)
    try:
        module = _cifar10_actions()
    except Exception:
        raise HTTPException(503, "Подготовка CIFAR-10 Python недоступна.") from None
    if not module.upload_allowed(index, scope):
        raise HTTPException(400, "Действие недоступно для этой лекции.")
    expected = int(module.expected_size())
    raw_length = request.headers.get("content-length")
    if raw_length is not None:
        try:
            declared = int(raw_length.strip())
        except (TypeError, ValueError):
            raise HTTPException(400, "Некорректный размер передаваемого архива.") from None
        if declared < 0:
            raise HTTPException(400, "Некорректный размер передаваемого архива.")
        if declared > expected:
            raise HTTPException(413, "Архив CIFAR-10 превышает допустимый размер.")
        if declared != expected:
            raise HTTPException(
                400,
                f"Размер выбранного архива ({declared} байт) не совпадает с ожидаемым ({expected} байт).",
            )
    if not lock.acquire(False):
        raise HTTPException(409, "Уже выполняется другая задача.")
    temp_path = None
    submitted = False
    try:
        try:
            temp_path = module.create_upload_temp(Path(ROOT))
        except Exception as exc:
            error_type = getattr(module, "Cifar10Error", None)
            if isinstance(error_type, type) and isinstance(exc, error_type):
                raise HTTPException(400, str(exc)) from None
            raise HTTPException(503, "Не удалось подготовить приём архива CIFAR-10.") from None
        total = 0
        try:
            with open(temp_path, "wb") as stream:
                async for chunk in request.stream():
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > expected:
                        raise HTTPException(413, "Архив CIFAR-10 превышает допустимый размер.")
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(400, "Передача архива прервана; временный файл удалён.") from None
        if total != expected:
            raise HTTPException(
                400,
                f"Размер переданного архива ({total} байт) не совпадает с ожидаемым ({expected} байт).",
            )
        action_name = f"cifar10:upload:{scope}"
        initial_installed = installed()
        initial_setup = _setup_state(index)
        job = {
            "id": uuid.uuid4().hex,
            "index": index,
            "action": action_name,
            "state": "running",
            "message": "Проверка архива CIFAR-10 и установка…",
        }
        initial_job = dict(job)
        _replace_setup_job(job)
        try:
            pool.submit(_run_cifar10_upload_job, job, index, action_name, module, temp_path)
        except Exception:
            lock.release()
            with setup_job_lock:
                job["state"] = "error"
                job["message"] = "Не удалось запустить подготовку."
            raise HTTPException(503, "Не удалось запустить подготовку.") from None
        submitted = True
        return dict(installed=initial_installed, setup=initial_setup, job=initial_job)
    finally:
        if not submitted:
            if temp_path is not None:
                try:
                    module.cleanup_temp(temp_path)
                except Exception:
                    pass
            try:
                lock.release()
            except RuntimeError:
                pass


@router.get("/{index}/setup")
def setup_status(request: Request, index: int):
    if index not in LECTURES:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_host(request)
    return _setup_response(index)


@router.post("/{index}/setup")
def setup_start(request: Request, action: SetupAction, index: int):
    if index not in LECTURES:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_write(request)
    action_name = action.action
    weights = False
    materials = False
    cifar10 = False
    l13_reserve = False
    if action_name.startswith("weights:"):
        if index != L06_INDEX or action_name not in L06_WEIGHT_ACTIONS:
            raise HTTPException(400, "Действие недоступно для этой лекции.")
        try:
            module = _weights_actions()
        except Exception:
            raise HTTPException(503, "Подготовка весов недоступна.") from None
        weights = True
    elif action_name == l13_ddpm.ACTION:
        if not l13_ddpm.allowed(index, action_name):
            raise HTTPException(400, "Действие недоступно для этой лекции.")
        module = l13_ddpm
        l13_reserve = True
    elif action_name.startswith("github:"):
        try:
            module = _materials_actions()
            ok = module.allowed(index, action_name)
        except Exception:
            raise HTTPException(503, "Подготовка материалов недоступна.") from None
        if not ok:
            raise HTTPException(400, "Действие недоступно для этой лекции.")
        materials = True
    elif action_name.startswith("cifar10:"):
        try:
            module = _cifar10_actions()
            ok = module.allowed(index, action_name)
        except Exception:
            raise HTTPException(503, "Подготовка CIFAR-10 Python недоступна.") from None
        if not ok:
            raise HTTPException(400, "Действие недоступно для этой лекции.")
        cifar10 = True
    else:
        try:
            module = _setup_actions()
        except ImportError:
            raise HTTPException(503, "Подготовка недоступна.") from None
        if not module.allowed(index, action_name):
            raise HTTPException(400, "Действие недоступно для этой лекции.")
    if not lock.acquire(False):
        raise HTTPException(409, "Уже выполняется другая задача.")
    submitted = False
    try:
        initial_installed = installed()
        initial_setup = _setup_state(index)
        job = {
            "id": uuid.uuid4().hex,
            "index": index,
            "action": action_name,
            "state": "running",
            "message": "Подготовка выполняется…",
        }
        initial_job = dict(job)
        _replace_setup_job(job)
        try:
            if weights:
                pool.submit(_run_weights_job, job, index, action_name, module)
            elif l13_reserve:
                pool.submit(_run_setup_job, job, index, action_name, module)
            elif materials:
                pool.submit(_run_materials_job, job, index, action_name, module)
            elif cifar10:
                pool.submit(_run_cifar10_job, job, index, action_name, module)
            else:
                pool.submit(_run_setup_job, job, index, action_name, module)
        except Exception:
            with setup_job_lock:
                job["state"] = "error"
                job["message"] = "Не удалось запустить подготовку."
            raise HTTPException(503, "Не удалось запустить подготовку.") from None
        submitted = True
        return dict(installed=initial_installed, setup=initial_setup, job=initial_job)
    finally:
        if not submitted:
            lock.release()


class Action(BaseModel):
    code: str | None = Field(default=None, max_length=100000)


@router.post("/run")
@router.post("/{index}/run")
def run(request: Request, action: Action, index: int = 1, stream: bool = False):
    if index not in LECTURES:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_write(request)
    if not lock.acquire(False):
        raise HTTPException(409, "Ядро занято.")

    def perform(notify=None):
        try:
            if action.code is None:
                if active_index == index:
                    close()
                return None
            return execute(action.code, index, notify)
        except HTTPException:
            raise
        except Exception as exc:
            close()
            raise HTTPException(503, f"Ядро остановлено. Проверьте {INSTALLERS[index]}. {exc}") from exc
        finally:
            lock.release()

    streaming = stream and action.code is not None
    updates = Queue(maxsize=32) if streaming else None

    def notify(text):
        try:
            updates.put_nowait(text)
        except Full:
            pass  # Final output is collected independently.

    try:
        future = pool.submit(perform, notify if streaming else None)
    except Exception:
        lock.release()
        raise
    if not streaming:
        return future.result()

    # Wake a reader waiting for stdout as soon as a quiet cell finishes.
    # If the queue is full, the reader already has work and will see future.done().
    future.add_done_callback(lambda _: notify(None))

    def events():
        while not future.done() or not updates.empty():
            try:
                text = updates.get(timeout=1)
                if text is None:
                    break
                event = {"text": text}
            except Empty:
                event = {"heartbeat": True}
            yield json.dumps(event) + "\n"
        try:
            event = {"result": future.result()}
        except HTTPException as exc:
            event = {"error": exc.detail}
        yield json.dumps(event) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.post("/{index}/interrupt")
def interrupt(request: Request, index: int):
    if index not in LECTURES:
        raise HTTPException(404, "Для этой лекции выполнение недоступно.")
    _check_write(request)
    with run_cond:
        state = current_run
        if state is None or state["done"] or state["index"] != index:
            raise HTTPException(409, "Ячейка не выполняется.")
        state["signals"] += 1
        run_id = state["id"]
        run_cond.notify_all()
    return dict(ok=True, run_id=run_id)
