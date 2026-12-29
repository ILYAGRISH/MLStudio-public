"""Safe preparation actions for live lectures.

Only fixed actions from a small allowlist are accepted.  Client input is never
used as a command, path, URL or subprocess argument.  Package installation uses
``uv`` with a fixed argv list and only the shared ``.venv-live`` environment.
Data and asset actions use the standard tools with fixed sources and never
overwrite existing user files or metadata.
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

from tools import download_airline, download_mnist, live_assets

ROOT = Path(__file__).resolve().parents[1]

BASE_REQUIREMENTS = "requirements-live-roll.txt"
L03_REQUIREMENTS = "requirements-live-l03.txt"
GROUP_REQUIREMENTS = {
    "l06-start": "requirements-live-roll-l06-start.txt",
    "l04": "requirements-live-roll-l04.txt",
    "vision": "requirements-live-roll-vision.txt",
    "l09": "requirements-live-roll-l09.txt",
    "l10": "requirements-live-roll-l10.txt",
    "l11": "requirements-live-roll-l11.txt",
    "l13": "requirements-live-roll-l13.txt",
    "l14": "requirements-live-roll-l14.txt",
    "l15": "requirements-live-roll-l15.txt",
}
# Lecture actions are named after the lecture, while l05/l06/l07/l08/l12 share
# the same "vision" group, exactly like install-live-roll.bat and
# tools.live_roll_setup.GROUPS/ALIASES.
LECTURE_ACTION_GROUPS = {
    "l04": "l04",
    "l05": "vision",
    "l06": "vision",
    "l07": "vision",
    "l08": "vision",
    "l09": "l09",
    "l10": "l10",
    "l11": "l11",
    "l12": "vision",
    "l13": "l13",
    "l14": "l14",
    "l15": "l15",
}
MNIST_LECTURES = {4, 6, 11}  # L05, L07, L12
UV_TIMEOUT = 1800
VENV_TIMEOUT = 300
DIAGNOSTICS_TIMEOUT = 120
DATA_TIMEOUT = 180
L03_TIMEOUT = 300
MAX_ANSCOMBE_BYTES = 1024 * 1024
L03_CALIFORNIA_RAW = "cal_housing_py3.pkz"

_UNSAFE_PATH = "Обнаружен небезопасный путь или ссылка в папке данных. Подготовка остановлена."
_INCOMPLETE = (
    "Данные подготовлены не полностью; существующие файлы и метаданные "
    "не перезаписываются. Завершите подготовку вручную."
)
_UNAVAILABLE = "Действие недоступно для этой лекции."


class SetupError(Exception):
    """Expected preparation error with a short, safe Russian message."""


def _valid_index(index: object) -> bool:
    return isinstance(index, int) and not isinstance(index, bool) and 0 <= index < 15


def _asset_resource(index: int, name: str):
    if not isinstance(name, str) or not name:
        return None
    try:
        lecture = f"L{index + 1:02d}"
        resources = live_assets.CATALOG.get(lecture)
        if not isinstance(resources, dict):
            return None
        resource = resources.get(name)
    except Exception:
        return None
    if resource is None:
        return None
    if getattr(resource, "manual", None) or not getattr(resource, "url", None):
        return None
    return resource


def _allowed(index: object, action: object) -> bool:
    if not _valid_index(index) or not isinstance(action, str):
        return False
    own = f"l{index + 1:02d}"
    if action == "install:base":
        return True
    if action == "install:l03":
        return own == "l03"
    if action == "install:l06-start":
        return own == "l06"
    if action.startswith("install:"):
        suffix = action[len("install:"):]
        return suffix == own and suffix in LECTURE_ACTION_GROUPS
    if action.startswith("asset:"):
        return _asset_resource(index, action[len("asset:"):]) is not None
    if action == "data:anscombe":
        return index == 1
    if action == "data:airline":
        return index == 8
    if action == "data:mnist":
        return index in MNIST_LECTURES
    if action == "data:l03":
        return index == 2
    return False


def allowed(index: int, action: str) -> bool:
    """Return whether action is in the strict allowlist for this lecture."""
    try:
        return _allowed(index, action)
    except Exception:
        return False


def _lstat(path: Path):
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError:
        raise SetupError(_UNSAFE_PATH) from None


def _is_link(st) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _check_dir(path: Path) -> None:
    st = _lstat(path)
    if st is None:
        return
    if _is_link(st) or not stat.S_ISDIR(st.st_mode):
        raise SetupError(_UNSAFE_PATH)


def _file_exists(path: Path) -> bool:
    st = _lstat(path)
    if st is None:
        return False
    if _is_link(st) or not stat.S_ISREG(st.st_mode):
        raise SetupError(_UNSAFE_PATH)
    return True


def _safe_dataset_base(dataset: str) -> Path:
    root = Path(ROOT)
    storage = root / "storage"
    datasets = storage / "datasets"
    base = datasets / dataset
    for directory in (storage, datasets, base, base / "raw"):
        _check_dir(directory)
    return base


def _run_process(args: list[str], *, timeout: float, timeout_message: str,
                 failure_message: str, missing_message: str | None = None):
    kwargs = {
        "cwd": Path(ROOT),
        "shell": False,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(list(args), **kwargs)
    except FileNotFoundError:
        raise SetupError(missing_message or failure_message) from None
    except subprocess.TimeoutExpired:
        raise SetupError(timeout_message) from None
    except OSError:
        raise SetupError(failure_message) from None
    if getattr(completed, "returncode", 1) != 0:
        raise SetupError(failure_message) from None
    return completed


def _verify_live_environment() -> None:
    env = Path(ROOT) / ".venv-live"
    python = env / "Scripts" / "python.exe"
    state = _lstat(python)
    if state is None or _is_link(state) or not stat.S_ISREG(state.st_mode):
        raise SetupError(
            "Установка завершилась, но окружение подготовки не готово: "
            "не найден Python. Проверьте установку и повторите попытку."
        )
    kernels = env / "share" / "jupyter" / "kernels"
    for directory in (env / "share", env / "share" / "jupyter", kernels):
        _check_dir(directory)
    try:
        specs = list(kernels.glob("*/kernel.json")) if kernels.exists() else []
    except OSError:
        specs = []
    for spec in specs:
        if _lstat(spec) is not None:
            _file_exists(spec)
    if not any(_lstat(spec) is not None for spec in specs):
        raise SetupError(
            "Установка завершилась, но окружение подготовки не готово: "
            "не найдено ядро Jupyter. Проверьте установку и повторите попытку."
        )


def _run_diagnostics(group: str) -> None:
    python = Path(ROOT) / ".venv-live" / "Scripts" / "python.exe"
    args = [
        str(python), "-X", "utf8", "-m", "tools.live_roll_setup",
        "--group", "base",
    ]
    requires = ["--require", "base"]
    if group in GROUP_REQUIREMENTS:
        args += ["--group", group]
        requires += ["--require", group]
    args += requires
    _run_process(
        args,
        timeout=DIAGNOSTICS_TIMEOUT,
        timeout_message=(
            "Превышено время ожидания проверки окружения подготовки. Повторите попытку."
        ),
        failure_message=(
            "Установка завершилась, но проверка окружения подготовки не прошла. "
            "Проверьте установленные библиотеки и повторите попытку."
        ),
        missing_message="Не найден Python окружения подготовки.",
    )


def _install(group: str) -> str:
    root = Path(ROOT)
    venv = root / ".venv-live"
    scripts = venv / "Scripts"
    python = scripts / "python.exe"
    for directory in (venv, scripts):
        st = _lstat(directory)
        if st is not None and (_is_link(st) or not stat.S_ISDIR(st.st_mode)):
            raise SetupError("Небезопасное расположение окружения подготовки.")
    python_state = _lstat(python)
    if python_state is not None and (
            _is_link(python_state) or not stat.S_ISREG(python_state.st_mode)):
        raise SetupError("Небезопасное расположение окружения подготовки.")
    if python_state is None:
        if _lstat(venv) is not None:
            try:
                non_empty = any(venv.iterdir())
            except OSError:
                raise SetupError("Небезопасное расположение окружения подготовки.") from None
            if non_empty:
                raise SetupError(
                    "Папка .venv-live уже существует, но в ней нет Python. "
                    "Не пересоздаю её, чтобы не повредить неполное окружение; "
                    "восстановите окружение вручную или удалите папку .venv-live."
                )
        _run_process(
            ["uv", "venv", "--python", "3.12", ".venv-live"],
            timeout=VENV_TIMEOUT,
            timeout_message="Превышено время ожидания создания окружения подготовки.",
            failure_message="Не удалось создать окружение подготовки.",
            missing_message="Не найден uv. Установите uv и повторите попытку.",
        )

    args = ["uv", "pip", "install", "--python", ".venv-live", "-r", BASE_REQUIREMENTS]
    if group == "l03":
        args += ["-r", L03_REQUIREMENTS]
    elif group != "base":
        filename = GROUP_REQUIREMENTS.get(group)
        if filename is None:
            raise SetupError(_UNAVAILABLE)
        args += ["-r", filename]

    _run_process(
        args,
        timeout=UV_TIMEOUT,
        timeout_message=(
            "Превышено время ожидания установки библиотек. Проверьте подключение "
            "к сети и повторите попытку."
        ),
        failure_message=(
            "Не удалось установить библиотеки. Проверьте подключение к сети, "
            "свободное место на диске и повторите попытку."
        ),
        missing_message="Не найден uv. Установите uv и повторите попытку.",
    )
    _verify_live_environment()
    _run_diagnostics(group)
    return "Библиотеки установлены."


def _failure_text(label: str, exc: BaseException | None = None) -> str:
    text = str(exc).lower() if exc is not None else ""
    timeout = isinstance(exc, TimeoutError) or any(
        marker in text for marker in ("тайм-аут", "таймаут", "timeout", "timed out")
    )
    if timeout:
        return (
            f"Не удалось скачать {label}: превышено время ожидания. "
            "Проверьте подключение к сети и повторите попытку."
        )
    return (
        f"Не удалось подготовить {label}. Проверьте подключение к сети, "
        "свободное место на диске и повторите попытку."
    )


def _prepare_asset(index: int, name: str) -> str:
    resource = _asset_resource(index, name)
    if resource is None:
        raise SetupError(_UNAVAILABLE)
    lecture = f"L{index + 1:02d}"
    label = f"файл {name}"
    try:
        result = live_assets.fetch(lecture, name, root=ROOT)
    except SetupError:
        raise
    except Exception as exc:
        raise SetupError(_failure_text(label, exc)) from None
    status = result.get("status") if isinstance(result, dict) else None
    if status == "exists":
        return "Файл уже на месте и не перезаписан."
    if status in ("downloaded", "reused"):
        return "Файл подготовлен."
    raise SetupError("Не удалось подтвердить подготовку файла. Проверьте его вручную.")


def _run_fixed_module(module: str, label: str, *, timeout: float,
                      executable: str | None = None) -> None:
    args = [executable or sys.executable, "-X", "utf8", "-B", "-m", module]
    _run_process(
        args,
        timeout=timeout,
        timeout_message=(
            f"Не удалось скачать {label}: превышено время ожидания. "
            "Проверьте подключение к сети и повторите попытку."
        ),
        failure_message=(
            f"Не удалось подготовить {label}. Проверьте подключение к сети, "
            "свободное место на диске и повторите попытку."
        ),
        missing_message="Не найден Python для подготовки данных.",
    )


def _prepare_anscombe() -> str:
    base = _safe_dataset_base("anscombe")
    raw = base / "raw" / "anscombe.csv"
    manifest = base / "source.json"
    raw_present = _file_exists(raw)
    manifest_present = _file_exists(manifest)
    if raw_present:
        try:
            size = raw.stat().st_size
            if size > MAX_ANSCOMBE_BYTES:
                raise ValueError
            data = raw.read_bytes()
            valid = data.startswith(b"dataset,x,y") and len(data.splitlines()) == 45
        except OSError:
            raise SetupError(
                "Не удалось прочитать локальный файл Anscombe; он не изменён."
            ) from None
        except ValueError:
            valid = False
        if not valid:
            raise SetupError(
                "Локальный файл Anscombe повреждён и не перезаписан; проверьте его вручную."
            )
        if manifest_present:
            return "Данные Anscombe уже подготовлены."
    elif manifest_present:
        raise SetupError(
            "Файл метаданных Anscombe уже существует без файла данных и не перезаписывается. "
            + _INCOMPLETE
        )
    _run_fixed_module("tools.live_data", "данные Anscombe", timeout=DATA_TIMEOUT)
    return "Данные Anscombe подготовлены."


def _prepare_airline() -> str:
    base = _safe_dataset_base("airline")
    raw = base / "raw" / download_airline.FILENAME
    manifest = base / "source.json"
    raw_present = _file_exists(raw)
    manifest_present = _file_exists(manifest)
    if raw_present:
        try:
            download_airline.validate_file(raw)
        except Exception:
            raise SetupError(
                "Локальный файл AirPassengers повреждён или не совпадает с эталоном. "
                "Он не перезаписан; проверьте его вручную."
            ) from None
        if manifest_present:
            try:
                download_airline.verify_dataset(base)
            except Exception:
                raise SetupError(
                    "Файл метаданных AirPassengers не совпадает с данными и не перезаписан. "
                    "Проверьте его вручную."
                ) from None
            return "Данные AirPassengers уже подготовлены."
    elif manifest_present:
        raise SetupError(
            "Файл метаданных AirPassengers уже существует без файла данных и не перезаписывается. "
            + _INCOMPLETE
        )
    try:
        download_airline.download_dataset(root=base)
    except SetupError:
        raise
    except Exception as exc:
        raise SetupError(_failure_text("данные AirPassengers", exc)) from None
    return "Данные AirPassengers подготовлены."


def _prepare_mnist() -> str:
    base = _safe_dataset_base("mnist")
    raw_dir = base / "raw"
    manifest = base / "source.json"
    targets = []
    present = []
    for spec in download_mnist.FILES:
        name = spec.get("name") if isinstance(spec, dict) else None
        if not isinstance(name, str) or not name or "/" in name or "\\" in name:
            raise SetupError("Не удалось проверить список файлов MNIST.")
        target = raw_dir / name
        targets.append((target, spec))
        present.append(_file_exists(target))
    manifest_present = _file_exists(manifest)

    for (target, spec), exists in zip(targets, present):
        if not exists:
            continue
        try:
            download_mnist.validate_file(target, spec)
        except Exception:
            raise SetupError(
                "Локальный файл MNIST повреждён или не совпадает с эталоном. "
                "Он не перезаписан; проверьте его вручную."
            ) from None

    if all(present):
        if manifest_present:
            try:
                download_mnist.verify_dataset(base)
            except Exception:
                raise SetupError(
                    "Файл метаданных MNIST не совпадает с данными и не перезаписан. "
                    "Проверьте его вручную."
                ) from None
            return "Данные MNIST уже подготовлены."
    elif manifest_present:
        raise SetupError(
            "Файл метаданных MNIST уже существует без полного набора файлов и не перезаписывается. "
            + _INCOMPLETE
        )

    try:
        download_mnist.download_dataset(root=base)
    except SetupError:
        raise
    except Exception as exc:
        raise SetupError(_failure_text("данные MNIST", exc)) from None
    return "Данные MNIST подготовлены."


def _check_l03_clean(base: Path) -> None:
    raw = base / "raw"
    if not raw.exists():
        return
    try:
        if any(raw.iterdir()):
            raise SetupError(_INCOMPLETE)
    except OSError:
        raise SetupError(_UNSAFE_PATH) from None


def _prepare_l03() -> str:
    heart = _safe_dataset_base("heart")
    california = _safe_dataset_base("california_housing")
    heart_raw = heart / "raw" / "heart.csv"
    heart_manifest = heart / "source.json"
    california_raw = california / "raw" / L03_CALIFORNIA_RAW
    california_manifest = california / "source.json"
    paths = (heart_raw, heart_manifest, california_raw, california_manifest)
    present = [_file_exists(path) for path in paths]
    if all(present):
        return "Данные L03 уже подготовлены."
    if any(present):
        raise SetupError(_INCOMPLETE)

    # The standard L03 downloader rewrites both source.json files.  Only run it
    # from a completely clean state, so existing files and metadata are never
    # replaced; partial states are intentionally left for manual completion.
    _check_l03_clean(heart)
    _check_l03_clean(california)

    root = Path(ROOT)
    venv = root / ".venv-live"
    scripts = venv / "Scripts"
    python = scripts / "python.exe"
    for directory in (venv, scripts):
        st = _lstat(directory)
        if st is not None and (_is_link(st) or not stat.S_ISDIR(st.st_mode)):
            raise SetupError("Небезопасное расположение окружения подготовки.")
    st = _lstat(python)
    if st is None or _is_link(st) or not stat.S_ISREG(st.st_mode):
        raise SetupError("Сначала установите базовые библиотеки для L03.")
    _run_fixed_module(
        "tools.download_live_l03",
        "данные L03",
        timeout=L03_TIMEOUT,
        executable=str(python),
    )
    return "Данные L03 подготовлены."


def perform(index: int, action: str) -> str:
    """Execute one allowlisted action and return a short Russian success text."""
    if not _allowed(index, action):
        raise SetupError(_UNAVAILABLE)
    try:
        if action == "install:base":
            return _install("base")
        if action == "install:l03":
            return _install("l03")
        if action == "install:l06-start":
            return _install("l06-start")
        if action.startswith("install:"):
            suffix = action[len("install:"):]
            group = LECTURE_ACTION_GROUPS.get(suffix)
            if group is None:
                raise SetupError(_UNAVAILABLE)
            return _install(group)
        if action.startswith("asset:"):
            return _prepare_asset(index, action[len("asset:"):])
        if action == "data:anscombe":
            return _prepare_anscombe()
        if action == "data:airline":
            return _prepare_airline()
        if action == "data:mnist":
            return _prepare_mnist()
        if action == "data:l03":
            return _prepare_l03()
        raise SetupError(_UNAVAILABLE)
    except SetupError:
        raise
    except Exception:
        raise SetupError("Не удалось выполнить подготовку.") from None
