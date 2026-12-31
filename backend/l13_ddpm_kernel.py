"""Local kernel helpers for the L13 independently trained DDPM analog reserve.

Copied into storage/live/L13 under a content-hashed name by live_course.prepare.
No network, model loading, pickle, archive unpacking or arbitrary path reads.
"""
from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

FILES = {
    "samples/0009.png": (89074, "423c06666290ef3b46cfa39a413ecab065821dfb11867fef359e2db918c80e27"),
    "metrics.json": (196037, "09e12624fba1c711f44faa22436590db42b327e83d5193da36b61b5ec5d7568d"),
}


def _is_link(path: Path) -> bool:
    try:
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


def _verified(base: Path, rel: str):
    if not isinstance(rel, str) or rel not in FILES:
        raise ValueError("L13 DDPM: неизвестный файл резерва.")
    current = Path(base)
    if _is_link(current) or not current.is_dir():
        raise FileNotFoundError("L13 DDPM: рабочий каталог недоступен.")
    parts = rel.split("/")
    for part in parts[:-1]:
        current = current / part
        if _is_link(current):
            raise ValueError("L13 DDPM: ссылки в пути резерва запрещены.")
        if not current.exists():
            raise FileNotFoundError("L13 DDPM: файл резерва отсутствует.")
        if not current.is_dir():
            raise ValueError("L13 DDPM: ожидается каталог резерва.")
    target = current / parts[-1]
    if _is_link(target):
        raise ValueError("L13 DDPM: ссылки в пути резерва запрещены.")
    try:
        st = target.lstat()
    except FileNotFoundError:
        raise FileNotFoundError("L13 DDPM: файл резерва отсутствует.") from None
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("L13 DDPM: ожидается обычный файл резерва.")
    size, digest = FILES[rel]
    if st.st_size != size:
        raise ValueError("L13 DDPM: размер файла резерва не совпадает.")
    try:
        data = target.read_bytes()
    except OSError:
        raise FileNotFoundError("L13 DDPM: не удалось прочитать файл резерва.") from None
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("L13 DDPM: SHA-256 файла резерва не совпадает.")
    return target, data


def l13_ddpm_require() -> dict:
    """Verify the locally prepared L13 analog and return paths/metadata (no network)."""
    base = Path(__file__).absolute().parent / "mlstudio_ddpm_analog" / "ddpm-fmnist-28"
    try:
        sample_path, _ = _verified(base, "samples/0009.png")
        metrics_path, metrics_raw = _verified(base, "metrics.json")
    except FileNotFoundError:
        raise FileNotFoundError(
            "Резерв ML Studio L13 не подготовлен. Нажмите «Установить» в окне подготовки "
            "и выберите «Подготовить резерв ML Studio»; авторский ddpm_fmnist_28.zip не подменяется."
        ) from None
    except (OSError, ValueError):
        raise RuntimeError(
            "Резерв ML Studio L13 повреждён или недоступен (проверка SHA-256 не пройдена). "
            "Переподготовьте резерв; авторский ddpm_fmnist_28.zip не подменяется и сеть не используется."
        ) from None
    try:
        payload = json.loads(metrics_raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise RuntimeError("Резерв ML Studio L13: metrics.json повреждён.") from None
    loss = payload.get("loss") if isinstance(payload, dict) else None
    lr = payload.get("lr") if isinstance(payload, dict) else None
    if (not isinstance(loss, list) or not isinstance(lr, list) or len(loss) != 4690
            or len(lr) != 4690 or payload.get("steps") != 4690 or payload.get("epochs") != 10):
        raise RuntimeError("Резерв ML Studio L13: неожиданный формат metrics.json.")
    return {
        "reserve_dir": "mlstudio_ddpm_analog/ddpm-fmnist-28",
        "sample_rel": "mlstudio_ddpm_analog/ddpm-fmnist-28/samples/0009.png",
        "metrics_rel": "mlstudio_ddpm_analog/ddpm-fmnist-28/metrics.json",
        "sample_path": str(sample_path),
        "metrics_path": str(metrics_path),
        "sample_sha256": FILES["samples/0009.png"][1],
        "metrics_sha256": FILES["metrics.json"][1],
        "steps": 4690,
        "epochs": 10,
        "is_original": False,
    }


def l13_ddpm_visual_log(log_dir=None):
    """Local adapter compatible with L13 visual_log(log_dir): loss (log) + lr from real logs.

    The optional log_dir argument is accepted for call compatibility; data is read
    only from the verified prepared mlstudio_ddpm_analog/ddpm-fmnist-28/metrics.json.
    """
    import matplotlib.pyplot as plt

    info = l13_ddpm_require()
    with open(info["metrics_path"], "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    loss = payload["loss"]
    lr = payload["lr"]
    if len(loss) != 4690 or len(lr) != 4690:
        raise RuntimeError("Резерв ML Studio L13: неверная длина рядов loss/lr.")
    steps = list(range(len(loss)))
    fig, axs = plt.subplots(2, 1, figsize=(12, 7))
    axs[0].plot(steps, loss, label="loss")
    axs[0].set_yscale("log")
    axs[0].set_ylabel("loss")
    axs[0].set_xlabel("iter")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)
    axs[1].plot(steps, lr, label="lr", color="tab:orange")
    axs[1].set_ylabel("lr")
    axs[1].set_xlabel("iter")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)
    fig.suptitle("Учебный аналог ML Studio L13: реальные loss и lr (4690 шагов; не оригинал)")
    fig.tight_layout()
    plt.show()
