"""L13 independently trained DDPM Fashion-MNIST analog reserve.

Only the lightweight, verified Python-side files are stored in
course-reserve/examples/L13/ddpm-fmnist-28-analog:
  * samples/0009.png — real generated 10x10 grid (10 epochs, seed 42)
  * metrics.json     — real per-step loss/lr logs (4690 steps, full precision)

No archive, model weights, checkpoints, tfevents or machine-specific metadata
are shipped.  Reading is side-effect free; explicit preparation copies verified
files into an isolated work subdirectory and never overwrites differing files.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_FILE = Path(__file__).with_name("l13_ddpm_kernel.py")
KIT_REL = ("course-reserve", "examples", "L13", "ddpm-fmnist-28-analog")
RESERVE_REL = ("storage", "live", "L13", "mlstudio_ddpm_analog", "ddpm-fmnist-28")
RESERVE_DISPLAY = "storage/live/L13/mlstudio_ddpm_analog/ddpm-fmnist-28"
KERNEL_REL = "mlstudio_ddpm_analog/ddpm-fmnist-28"
AUTHOR_DIR = "ddpm-fmnist-28"
FILES = {
    "samples/0009.png": (89074, "423c06666290ef3b46cfa39a413ecab065821dfb11867fef359e2db918c80e27"),
    "metrics.json": (196037, "09e12624fba1c711f44faa22436590db42b327e83d5193da36b61b5ec5d7568d"),
}
ACTION = "l13:reserve"


class DdpmError(Exception):
    """Expected explicit preparation/verification failure."""


SetupError = DdpmError


def _is_link(path: Path, st=None) -> bool:
    try:
        if st is None:
            st = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return True
    try:
        return bool(hasattr(path, "is_junction") and path.is_junction())
    except OSError:
        return True


def _join_safe(root: Path, parts: tuple[str, ...], *, create: bool = False) -> Path:
    current = Path(root)
    try:
        st = current.lstat()
    except OSError:
        if not create:
            raise DdpmError("Каталог установки ML Studio недоступен.")
        raise
    if _is_link(current, st) or not stat.S_ISDIR(st.st_mode):
        raise DdpmError("Корень установки ML Studio недоступен или является ссылкой.")
    for part in parts:
        current = current / part
        try:
            st = current.lstat()
        except FileNotFoundError:
            if not create:
                raise
            current.mkdir()
            continue
        if _is_link(current, st):
            raise DdpmError("Обнаружена ссылка в пути резерва L13; действие остановлено.")
        if not stat.S_ISDIR(st.st_mode):
            raise DdpmError("Ожидался каталог в пути резерва L13.")
    return current


def _read_verified(root: Path, parts: tuple[str, ...], rel: str):
    base = _join_safe(Path(root), parts, create=False)
    current = base
    rel_parts = rel.split("/")
    for part in rel_parts[:-1]:
        current = current / part
        try:
            st = current.lstat()
        except FileNotFoundError:
            raise FileNotFoundError(f"Нет файла резерва L13: {rel}") from None
        if _is_link(current, st) or not stat.S_ISDIR(st.st_mode):
            raise DdpmError(f"Некорректный путь резерва L13: {rel}")
    target = current / rel_parts[-1]
    try:
        st = target.lstat()
    except FileNotFoundError:
        raise FileNotFoundError(f"Нет файла резерва L13: {rel}") from None
    if _is_link(target, st) or not stat.S_ISREG(st.st_mode):
        raise DdpmError(f"Файл резерва L13 не является обычным файлом: {rel}")
    expected_bytes, expected_sha = FILES[rel]
    if st.st_size != expected_bytes:
        raise DdpmError(f"Размер файла резерва L13 не совпадает: {rel}")
    try:
        data = target.read_bytes()
    except OSError:
        raise DdpmError(f"Не удалось прочитать файл резерва L13: {rel}") from None
    if len(data) != expected_bytes or hashlib.sha256(data).hexdigest() != expected_sha:
        raise DdpmError(f"SHA-256 файла резерва L13 не совпадает: {rel}")
    return data


def _validate_metrics(data: bytes) -> dict:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise DdpmError("Резерв L13: metrics.json повреждён.") from None
    if not isinstance(payload, dict) or payload.get("schema") != "mlstudio.l13.ddpm_analog.metrics.v1":
        raise DdpmError("Резерв L13: неожиданная схема metrics.json.")
    if payload.get("steps") != 4690 or payload.get("epochs") != 10 or payload.get("seed") != 42:
        raise DdpmError("Резерв L13: неожиданные параметры рядов metrics.json.")
    loss = payload.get("loss")
    lr = payload.get("lr")
    if not isinstance(loss, list) or not isinstance(lr, list) or len(loss) != 4690 or len(lr) != 4690:
        raise DdpmError("Резерв L13: неверная длина рядов loss/lr.")
    for values in (loss, lr):
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise DdpmError("Резерв L13: некорректное значение в рядах.")
    if payload.get("sample_sha256") != FILES["samples/0009.png"][1]:
        raise DdpmError("Резерв L13: хеш образца в metrics.json не совпадает.")
    return payload


def _bundle(root: Path):
    root = Path(root)
    sample = _read_verified(root, KIT_REL, "samples/0009.png")
    metrics_raw = _read_verified(root, KIT_REL, "metrics.json")
    metrics = _validate_metrics(metrics_raw)
    return sample, metrics_raw, metrics


def _prepared_status(root: Path):
    root = Path(root)
    try:
        _read_verified(root, RESERVE_REL, "samples/0009.png")
        _read_verified(root, RESERVE_REL, "metrics.json")
        return True, None
    except FileNotFoundError:
        return False, "Резерв ML Studio L13 ещё не подготовлен в storage/live/L13."
    except DdpmError as exc:
        return False, str(exc)
    except OSError:
        return False, "Не удалось проверить подготовленный резерв ML Studio L13."


def status(root=ROOT) -> dict:
    """Read-only status for UI/API; never writes or follows links."""
    base = {
        "available": False,
        "reserve_available": False,
        "reserve_ready": False,
        "is_original": False,
        "source_label": "Учебный аналог ML Studio (не оригинальный архив МГУ)",
        "author_output_dir": AUTHOR_DIR,
        "reserve_dir": KERNEL_REL,
        "reserve_work_dir": RESERVE_DISPLAY,
        "steps": 4690,
        "epochs": 10,
        "seed": 42,
        "sample_sha256": FILES["samples/0009.png"][1],
        "metrics_sha256": FILES["metrics.json"][1],
        "reason": None,
    }
    try:
        _sample, _metrics_raw, metrics = _bundle(root)
    except (DdpmError, OSError):
        base["reason"] = "Учебный аналог ML Studio L13 недоступен: файлы комплекта отсутствуют или не прошли проверку SHA-256."
        return base
    ready, ready_reason = _prepared_status(root)
    base.update({
        "available": True,
        "reserve_available": True,
        "reserve_ready": bool(ready),
        "loss_first": float(metrics["loss"][0]),
        "loss_last": float(metrics["loss"][-1]),
        "lr_first": float(metrics["lr"][0]),
        "lr_last": float(metrics["lr"][-1]),
        "reason": None if ready else ready_reason,
    })
    return base


def sample_bytes(root=ROOT) -> bytes:
    try:
        sample, _metrics_raw, _metrics = _bundle(root)
        return sample
    except FileNotFoundError:
        raise DdpmError("Учебный аналог ML Studio L13 недоступен: файл образца не найден.") from None
    except DdpmError:
        raise


def series_payload(root=ROOT) -> dict:
    try:
        _sample, _metrics_raw, metrics = _bundle(root)
    except (FileNotFoundError, DdpmError):
        raise DdpmError("Учебный аналог ML Studio L13 недоступен: ряды не прошли проверку.") from None
    return {
        "schema": "mlstudio.l13.ddpm_analog.series.v1",
        "is_original": False,
        "steps": 4690,
        "epochs": 10,
        "seed": 42,
        "loss": [float(x) for x in metrics["loss"]],
        "lr": [float(x) for x in metrics["lr"]],
    }


def allowed(index: object, action: object) -> bool:
    return index == 12 and action == ACTION


def prepare(root=ROOT) -> str:
    """Explicit local preparation into isolated storage/live/L13/mlstudio_ddpm_analog."""
    root = Path(root)
    try:
        sample, metrics_raw, _metrics = _bundle(root)
    except FileNotFoundError:
        raise DdpmError("Учебный аналог ML Studio L13 недоступен: файлы комплекта отсутствуют.") from None
    except DdpmError as exc:
        raise DdpmError(f"Учебный аналог ML Studio L13 недоступен: {exc}") from None
    payloads = {"samples/0009.png": sample, "metrics.json": metrics_raw}
    try:
        target_root = _join_safe(root, RESERVE_REL, create=True)
    except DdpmError:
        raise
    except OSError:
        raise DdpmError("Не удалось создать изолированный каталог резерва L13.") from None
    created = 0
    verified_existing = 0
    for rel, expected in (
        ("samples/0009.png", FILES["samples/0009.png"]),
        ("metrics.json", FILES["metrics.json"]),
    ):
        expected_bytes, expected_sha = expected
        rel_parts = rel.split("/")
        parent = target_root
        for part in rel_parts[:-1]:
            parent = parent / part
            try:
                st = parent.lstat()
            except FileNotFoundError:
                parent.mkdir()
                continue
            if _is_link(parent, st) or not stat.S_ISDIR(st.st_mode):
                raise DdpmError("Обнаружена ссылка или конфликт каталогов в резерве L13.")
        target = parent / rel_parts[-1]
        if target.exists() or (hasattr(target, "is_symlink") and target.is_symlink()):
            try:
                st = target.lstat()
            except OSError:
                raise DdpmError(f"Не удалось проверить существующий файл резерва L13: {rel}") from None
            if _is_link(target, st) or not stat.S_ISREG(st.st_mode):
                raise DdpmError(f"Конфликт файла резерва L13: {rel} не является обычным файлом; файл не перезаписывается.")
            try:
                old = target.read_bytes()
            except OSError:
                raise DdpmError(f"Не удалось прочитать существующий файл резерва L13: {rel}") from None
            if len(old) != expected_bytes or hashlib.sha256(old).hexdigest() != expected_sha:
                raise DdpmError(
                    f"Конфликт файла резерва L13: существующий {RESERVE_DISPLAY}/{rel} отличается "
                    "от проверенного аналога и не перезаписывается."
                )
            verified_existing += 1
            continue
        data = payloads[rel]
        wrote = False
        try:
            with open(target, "xb") as handle:
                wrote = True
                handle.write(data)
        except FileExistsError:
            # Race-safe re-check without overwrite.
            existing = target.read_bytes()
            if len(existing) != expected_bytes or hashlib.sha256(existing).hexdigest() != expected_sha:
                raise DdpmError(
                    f"Конфликт файла резерва L13: существующий {RESERVE_DISPLAY}/{rel} отличается "
                    "и не перезаписывается."
                )
            verified_existing += 1
            continue
        except OSError:
            if wrote:
                try:
                    target.unlink()
                except OSError:
                    pass
            raise DdpmError(f"Не удалось записать файл резерва L13: {rel}") from None
        created += 1
    return (
        "Резерв ML Studio L13 подготовлен локально (не оригинальный архив МГУ): "
        f"{RESERVE_DISPLAY} — создано файлов: {created}, проверено существующих: {verified_existing}. "
        "Авторский путь ddpm-fmnist-28 и файл ddpm_fmnist_28.zip не изменялись; сеть не использовалась."
    )


def perform(index: int, action: str) -> str:
    if not allowed(index, action):
        raise DdpmError("Действие недоступно для этой лекции.")
    return prepare(ROOT)


def kernel_helper_name() -> str:
    data = KERNEL_FILE.read_bytes()
    return "_live_l13_ddpm_" + hashlib.sha256(data).hexdigest()[:12]


def templates(codes):
    """Build explicitly marked reserve adaptations for L13 cells 332/333/335."""
    if not isinstance(codes, dict):
        return None
    try:
        helper = kernel_helper_name()
    except OSError:
        return None

    def get(cell: int) -> str | None:
        value = codes.get(cell, codes.get(str(cell)))
        return value if isinstance(value, str) else None

    c332, c333, c335 = get(332), get(333), get(335)
    if c332 is None or c333 is None or c335 is None:
        return None
    if "ddpm_fmnist_28.zip" not in c332 or "visual_log(" not in c335 or "samples/" not in c333:
        return None
    code332 = "\n".join([
        "# Резерв ML Studio L13: учебный аналог DDPM Fashion-MNIST (НЕ оригинальный архив ddpm_fmnist_28.zip).",
        "# Локальные файлы №333/335 уже подготовлены в изолированной папке mlstudio_ddpm_analog/ddpm-fmnist-28.",
        f"from {helper} import l13_ddpm_require",
        "info = l13_ddpm_require()",
        "print('Резерв ML Studio L13 готов:', info['reserve_dir'])",
        "print('Это не оригинальный архив МГУ: 100 сгенерированных изображений (10 эпох, 4690 шагов) и локальные ряды loss/lr.')",
        "print('samples/0009.png SHA-256:', info['sample_sha256'])",
    ])
    code333 = "\n".join([
        "# Резерв ML Studio L13: показ samples/0009.png без config из авторской цепочки.",
        f"from {helper} import l13_ddpm_require",
        "info = l13_ddpm_require()",
        "import matplotlib.pyplot as plt",
        "import matplotlib.image as mpimg",
        "plt.figure(figsize=(6, 6))",
        "image = mpimg.imread(info['sample_path'])",
        "plt.imshow(image)",
        "plt.axis('off')",
        "plt.title('Учебный аналог ML Studio · 100 изображений (10 эпох) · не оригинал', fontsize=10)",
        "plt.show()",
    ])
    code335 = "\n".join([
        "# Резерв ML Studio L13: локальный адаптер графиков по проверенным реальным loss/lr (без tbparse).",
        f"from {helper} import l13_ddpm_visual_log as visual_log",
        "visual_log('mlstudio_ddpm_analog/ddpm-fmnist-28')",
    ])
    return {"codes": {"332": code332, "333": code333, "335": code335}}
