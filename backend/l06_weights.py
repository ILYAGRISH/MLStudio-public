"""Safe preparation of L06 weights: verified reserve and offline training.

This module never imports torch and never calls torch.load. It only checks
fixed files under the given project root, copies the verified reserve or
publishes newly trained files created by tools.train_l06 in a temporary dir.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path

RESERVE_DIR = ("course-reserve", "examples", "L06")
RESERVE_PT = "2layer-mlstudio.pt"
RESERVE_JSON = "2layer-mlstudio.json"
LIVE_DIR = ("storage", "live", "L06")
TRAINED_RE = re.compile(r"^2layer-trained-[0-9a-f]{12}\.pt$")
CIFAR10_REL = ("storage", "datasets", "cifar10", "raw", "cifar-10-binary.tar.gz")
CIFAR10_BYTES = 170052171
TOTAL_TEST = 10000
TRAIN_SEED = 42
TRAIN_TIMEOUT = 1800.0
MAX_META_BYTES = 1024 * 1024
HASH_CHUNK = 1024 * 1024


class WeightsError(Exception):
    """Expected, safe Russian error for L06 weights preparation."""


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _is_link(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _safe_regular(root: Path, parts: tuple[str, ...]) -> os.stat_result | None:
    current = root
    for index, part in enumerate(parts):
        current = current / part
        try:
            st = _lstat(current)
        except OSError:
            return None
        if st is None or _is_link(st):
            return None
        if index < len(parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                return None
        else:
            if not stat.S_ISREG(st.st_mode):
                return None
            return st
    return None


def _safe_dir(root: Path, parts: tuple[str, ...]) -> os.stat_result | None:
    current = root
    for part in parts:
        current = current / part
        try:
            st = _lstat(current)
        except OSError:
            return None
        if st is None or _is_link(st) or not stat.S_ISDIR(st.st_mode):
            return None
    return st


def _ensure_dir(root: Path, parts: tuple[str, ...]) -> Path:
    current = root
    try:
        root_st = _lstat(current)
    except OSError:
        root_st = None
    if root_st is None or _is_link(root_st) or not stat.S_ISDIR(root_st.st_mode):
        raise WeightsError("Недоступна папка проекта ML Studio.")
    for part in parts:
        current = current / part
        try:
            st = _lstat(current)
        except OSError:
            raise WeightsError("Не удалось подготовить папку для весов L06.") from None
        if st is not None:
            if _is_link(st) or not stat.S_ISDIR(st.st_mode):
                raise WeightsError("Небезопасное расположение папки для весов L06.")
            continue
        try:
            current.mkdir()
        except OSError:
            raise WeightsError("Не удалось создать папку для весов L06.") from None
        try:
            st = _lstat(current)
        except OSError:
            st = None
        if st is None or _is_link(st) or not stat.S_ISDIR(st.st_mode):
            raise WeightsError("Небезопасное расположение папки для весов L06.")
    return current


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_meta(meta: object, pt_size: int) -> dict | None:
    if not isinstance(meta, dict):
        return None
    digest = meta.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        return None
    accuracy = meta.get("test_accuracy")
    if not _is_number(accuracy) or not 0.0 <= float(accuracy) <= 1.0:
        return None
    correct = meta.get("correct")
    total = meta.get("total")
    if not _is_int(correct) or not _is_int(total) or total != TOTAL_TEST:
        return None
    if correct < 0 or correct > total:
        return None
    for key in ("bytes", "size"):
        if key in meta:
            value = meta[key]
            if not _is_int(value) or value != pt_size:
                return None
    return {
        "sha256": digest.lower(),
        "accuracy": float(accuracy),
        "correct": int(correct),
        "total": int(total),
        "bytes": pt_size,
    }


def _inspect_pair(root: Path, pt_parts: tuple[str, ...],
                  json_parts: tuple[str, ...]) -> dict | None:
    try:
        pt_st = _safe_regular(root, pt_parts)
        json_st = _safe_regular(root, json_parts)
    except OSError:
        return None
    if pt_st is None or json_st is None or pt_st.st_size <= 0:
        return None
    if json_st.st_size <= 0 or json_st.st_size > MAX_META_BYTES:
        return None
    json_path = root.joinpath(*json_parts)
    pt_path = root.joinpath(*pt_parts)
    try:
        raw = json_path.read_bytes()
    except OSError:
        return None
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    info = _validate_meta(meta, pt_st.st_size)
    if info is None:
        return None
    try:
        digest = _sha256_file(pt_path)
    except OSError:
        return None
    if digest.lower() != info["sha256"]:
        return None
    return info


def _reserve_info(root: Path) -> dict | None:
    return _inspect_pair(
        root,
        RESERVE_DIR + (RESERVE_PT,),
        RESERVE_DIR + (RESERVE_JSON,),
    )


def _reserve_destination_ready(root: Path, info: dict) -> bool:
    try:
        st = _safe_regular(root, LIVE_DIR + (RESERVE_PT,))
    except OSError:
        return False
    if st is None or st.st_size <= 0 or st.st_size != info["bytes"]:
        return False
    try:
        return _sha256_file(root.joinpath(*LIVE_DIR, RESERVE_PT)).lower() == info["sha256"]
    except OSError:
        return False


def _latest_trained(root: Path) -> tuple[str, float] | None:
    try:
        if _safe_dir(root, LIVE_DIR) is None:
            return None
        live_dir = root.joinpath(*LIVE_DIR)
        with os.scandir(live_dir) as entries:
            names = [entry.name for entry in entries if TRAINED_RE.fullmatch(entry.name)]
    except OSError:
        return None
    best: tuple[int, str, float] | None = None
    for name in names:
        try:
            st = _safe_regular(root, LIVE_DIR + (name,))
        except OSError:
            continue
        if st is None or st.st_size <= 0:
            continue
        json_name = name[:-3] + ".json"
        info = _inspect_pair(root, LIVE_DIR + (name,), LIVE_DIR + (json_name,))
        if info is None:
            continue
        candidate = (st.st_mtime_ns, name, info["accuracy"])
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None:
        return None
    return best[1], best[2]


def _dataset_ready(root: Path) -> bool:
    try:
        st = _safe_regular(root, CIFAR10_REL)
    except OSError:
        return False
    return st is not None and st.st_size == CIFAR10_BYTES


def _venv_torch_ready(root: Path) -> bool:
    try:
        if _safe_regular(root, (".venv-live", "Scripts", "python.exe")) is None:
            return False
        site = root / ".venv-live" / "Lib" / "site-packages"
        if _safe_dir(root, (".venv-live", "Lib", "site-packages")) is None:
            return False
        with os.scandir(site) as entries:
            for entry in entries:
                name = entry.name.lower()
                try:
                    st = _lstat(Path(entry.path))
                except OSError:
                    continue
                if st is None or _is_link(st):
                    continue
                if name in ("torch", "torch.py") and (
                        stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                    return True
                if name.startswith("torch-") and name.endswith(".dist-info") \
                        and stat.S_ISDIR(st.st_mode):
                    metadata = Path(entry.path) / "METADATA"
                    meta_st = _safe_regular(Path(entry.path), ("METADATA",))
                    if meta_st is None:
                        continue
                    try:
                        text = metadata.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    for line in text.splitlines()[:64]:
                        if line.lower().startswith("name:"):
                            if re.sub(r"[-_.]+", "-", line.split(":", 1)[1].strip()).lower() == "torch":
                                return True
                            break
    except OSError:
        return False
    return False


def status(root: Path) -> dict:
    """Return read-only availability metadata for L06 weights."""
    root = Path(root)
    reserve_available = False
    reserve_ready = False
    reserve_accuracy: float | None = None
    trained_file: str | None = None
    trained_accuracy: float | None = None
    try:
        info = _reserve_info(root)
        if info is not None:
            reserve_available = True
            reserve_accuracy = info["accuracy"]
            reserve_ready = _reserve_destination_ready(root, info)
    except OSError:
        pass
    try:
        latest = _latest_trained(root)
        if latest is not None:
            trained_file, trained_accuracy = latest
    except OSError:
        pass
    try:
        dataset_ready = _dataset_ready(root)
    except OSError:
        dataset_ready = False
    return {
        "reserve_available": bool(reserve_available),
        "reserve_ready": bool(reserve_ready),
        "reserve_accuracy": reserve_accuracy,
        "trained_file": trained_file,
        "trained_accuracy": trained_accuracy,
        "dataset_ready": bool(dataset_ready),
    }


def _emit(progress, text: str) -> None:
    if callable(progress):
        try:
            progress(text)
        except Exception:
            pass


def _publish_new(src: Path, dest: Path) -> None:
    if os.path.lexists(dest):
        raise FileExistsError(str(dest))
    if os.name == "nt":
        os.rename(src, dest)
    else:
        os.link(src, dest)
        try:
            src.unlink()
        except OSError:
            pass


def _perform_reserve(root: Path, progress) -> str:
    info = _reserve_info(root)
    if info is None:
        raise WeightsError("Резервные веса L06 недоступны или не прошли проверку.")
    source = root.joinpath(*RESERVE_DIR, RESERVE_PT)
    live_dir = _ensure_dir(root, LIVE_DIR)
    dest = live_dir / RESERVE_PT
    try:
        st = _lstat(dest)
    except OSError:
        raise WeightsError("Не удалось проверить файл резервных весов L06.") from None
    if st is not None:
        if _is_link(st) or not stat.S_ISREG(st.st_mode):
            raise WeightsError("Файл резервных весов уже существует и не перезаписан.")
        if st.st_size == info["bytes"]:
            try:
                same = _sha256_file(dest).lower() == info["sha256"]
            except OSError:
                same = False
            if same:
                return (f"Резервные веса L06 уже установлены. "
                        f"Точность на тесте: {info['accuracy'] * 100:.2f}%.")
        raise WeightsError(
            "Файл резервных весов уже существует и не совпадает с проверенным резервом; "
            "он не перезаписан."
        )

    temp_path: Path | None = None
    try:
        fd, temp_name = tempfile.mkstemp(prefix=".l06-reserve-", suffix=".part", dir=live_dir)
        temp_path = Path(temp_name)
        digest = hashlib.sha256()
        total = 0
        try:
            with os.fdopen(fd, "wb") as out, open(source, "rb") as inp:
                while True:
                    chunk = inp.read(HASH_CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    digest.update(chunk)
                    out.write(chunk)
        except OSError:
            raise WeightsError("Не удалось скопировать резервные веса L06.") from None
        if total != info["bytes"] or digest.hexdigest().lower() != info["sha256"]:
            raise WeightsError("Резервные веса L06 не прошли проверку при копировании.")
        try:
            _publish_new(temp_path, dest)
            temp_path = None
        except (FileExistsError, OSError):
            raise WeightsError(
                "Файл резервных весов уже существует и не перезаписан."
            ) from None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass
    return (f"Резервные веса L06 установлены. "
            f"Точность на тесте: {info['accuracy'] * 100:.2f}%.")


def _ensure_archive(root: Path):
    from tools import download_cifar10
    return download_cifar10.ensure_archive(root)


def _validate_archive_result(root: Path, result: object) -> Path | None:
    if not isinstance(result, (str, os.PathLike)):
        return None
    path = Path(result)
    if not path.is_absolute():
        return None
    expected = root.joinpath(*CIFAR10_REL)
    try:
        same_path = os.path.normcase(os.path.abspath(str(path))) == os.path.normcase(
            os.path.abspath(str(expected))
        )
    except OSError:
        return None
    if not same_path or not _dataset_ready(root):
        return None
    return path


def _parse_json_line(line: object) -> dict | None:
    if not isinstance(line, str):
        return None
    text = line.strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _valid_final_metrics(metrics: dict | None) -> bool:
    if not isinstance(metrics, dict):
        return False
    accuracy = metrics.get("test_accuracy")
    correct = metrics.get("correct")
    total = metrics.get("total")
    if not _is_number(accuracy) or not 0.0 <= float(accuracy) <= 1.0:
        return False
    if not _is_int(correct) or not _is_int(total) or total != TOTAL_TEST:
        return False
    return 0 <= correct <= total


def _kill_process(proc) -> None:
    try:
        kill = getattr(proc, "kill", None)
        if callable(kill):
            kill()
    except Exception:
        pass
    try:
        wait = getattr(proc, "wait", None)
        if callable(wait):
            try:
                wait(timeout=5)
            except TypeError:
                wait()
    except Exception:
        pass


def _run_trainer(argv: list[str], root: Path, progress, timeout: float | None = None) -> dict:
    limit = TRAIN_TIMEOUT if timeout is None else timeout
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(root),
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception:
        raise WeightsError("Не удалось запустить обучение весов L06.") from None

    lines: queue.Queue = queue.Queue()

    def reader():
        try:
            stream = getattr(proc, "stdout", None)
            if stream is not None:
                for line in stream:
                    lines.put(line)
        except Exception:
            pass
        finally:
            lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    final_metrics: dict | None = None
    deadline = time.monotonic() + float(limit)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process(proc)
                raise WeightsError("Превышено время обучения весов L06.")
            try:
                line = lines.get(timeout=min(0.2, remaining))
            except queue.Empty:
                continue
            if line is None:
                break
            parsed = _parse_json_line(line)
            if parsed is None:
                continue
            if all(key in parsed for key in ("epoch", "epochs", "train_accuracy")):
                epoch = parsed.get("epoch")
                epochs = parsed.get("epochs")
                train_accuracy = parsed.get("train_accuracy")
                if (_is_int(epoch) and _is_int(epochs) and epochs > 0
                        and 1 <= epoch <= epochs
                        and _is_number(train_accuracy)
                        and 0.0 <= float(train_accuracy) <= 1.0):
                    _emit(
                        progress,
                        f"Эпоха {epoch} из {epochs} · точность на обучении "
                        f"{float(train_accuracy) * 100:.1f}%",
                    )
            if _valid_final_metrics(parsed):
                final_metrics = {
                    "test_accuracy": float(parsed["test_accuracy"]),
                    "correct": int(parsed["correct"]),
                    "total": int(parsed["total"]),
                }
        remaining = max(0.0, deadline - time.monotonic())
        try:
            returncode = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _kill_process(proc)
            raise WeightsError("Превышено время обучения весов L06.") from None
        except TypeError:
            returncode = proc.wait()
        except Exception:
            raise WeightsError("Не удалось завершить обучение весов L06.") from None
        if returncode != 0:
            raise WeightsError("Не удалось обучить веса L06.")
        if final_metrics is None:
            raise WeightsError("Обучение L06 не вернуло итоговую точность.")
        return final_metrics
    finally:
        pass


def _perform_train(root: Path, progress) -> str:
    if not _venv_torch_ready(root):
        raise WeightsError(
            "Не найдено готовое окружение .venv-live с PyTorch. "
            "Сначала установите пакеты для L06."
        )
    archive_ready = _dataset_ready(root)
    if not archive_ready:
        _emit(progress, "Загрузка CIFAR-10…")
        try:
            result = _ensure_archive(root)
        except Exception:
            raise WeightsError("Не удалось подготовить набор CIFAR-10.") from None
        if _validate_archive_result(root, result) is None:
            raise WeightsError("Не удалось подготовить набор CIFAR-10.")
    archive_path = root.joinpath(*CIFAR10_REL)
    python_path = root / ".venv-live" / "Scripts" / "python.exe"
    live_dir = _ensure_dir(root, LIVE_DIR)
    temp_root: Path | None = None
    try:
        final_name = None
        for _ in range(100):
            candidate = f"2layer-trained-{secrets.token_hex(6)}.pt"
            if not os.path.lexists(live_dir / candidate) and not os.path.lexists(
                live_dir / (candidate[:-3] + ".json")
            ):
                final_name = candidate
                break
        if final_name is None:
            raise WeightsError("Не удалось выбрать новое имя для обученных весов L06.")
        try:
            temp_root = Path(tempfile.mkdtemp(prefix=".l06-train-", dir=str(live_dir)))
        except OSError:
            raise WeightsError("Не удалось создать временную папку обучения L06.") from None
        temp_pt = temp_root / final_name
        temp_json = temp_root / (final_name[:-3] + ".json")
        argv = [
            str(python_path),
            "-B",
            "-X",
            "utf8",
            "-m",
            "tools.train_l06",
            "--archive",
            str(archive_path),
            "--output",
            str(temp_pt),
            "--seed",
            str(TRAIN_SEED),
        ]
        _run_trainer(argv, root, progress)
        temp_parts = LIVE_DIR + (temp_root.name, final_name)
        temp_json_parts = LIVE_DIR + (temp_root.name, temp_json.name)
        info = _inspect_pair(root, temp_parts, temp_json_parts)
        if info is None:
            raise WeightsError("Обученные веса L06 не прошли проверку.")
        final_pt = live_dir / final_name
        final_json = live_dir / (final_name[:-3] + ".json")
        if os.path.lexists(final_pt) or os.path.lexists(final_json):
            raise WeightsError("Файл обученных весов уже существует и не перезаписан.")
        published_pt = False
        try:
            _publish_new(temp_pt, final_pt)
            published_pt = True
            _publish_new(temp_json, final_json)
        except (FileExistsError, OSError):
            if published_pt:
                try:
                    final_pt.unlink()
                except OSError:
                    pass
            raise WeightsError("Не удалось сохранить обученные веса L06.") from None
        return (f"Обучение весов L06 завершено. "
                f"Точность на тесте: {info['accuracy'] * 100:.2f}%.")
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)


def perform(root: Path, action: str, progress) -> str:
    """Perform one fixed L06 weights action and return a safe Russian message."""
    root = Path(root)
    if action not in ("weights:reserve", "weights:train"):
        raise WeightsError("Неизвестное действие подготовки весов L06.")
    try:
        if action == "weights:reserve":
            return _perform_reserve(root, progress)
        return _perform_train(root, progress)
    except WeightsError:
        raise
    except Exception:
        raise WeightsError("Не удалось выполнить подготовку весов L06.") from None
