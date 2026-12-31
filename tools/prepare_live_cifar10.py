"""Подготовка CIFAR-10 Python (torchvision CIFAR10) в storage/live для L06/L07/L08/L10/L13.

CLI только stdlib, без сети и без pickle/torch:
  python -B -X utf8 -m tools.prepare_live_cifar10 --archive "D:\\...\\cifar-10-python.tar.gz" --lectures L06 L08
  python -B -X utf8 -m tools.prepare_live_cifar10 --archive ... --all --install

По умолчанию предпросмотр без записи; --install публикует 7 обязательных канонических
членов потоковым копированием (tarfile.extractfile), без перезаписи и без readme.html.
Опубликованная torchvision контрольная сумма архива — MD5 c58f30108f718f92721af3b95e74349a;
SHA-256 архива и членов ниже — ожидаемые, взяты из проверенного манифеста.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
import tarfile
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_NAME = "cifar-10-python.tar.gz"
ARCHIVE_SIZE = 170_498_071
ARCHIVE_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
BASE = "cifar-10-batches-py"
CHUNK = 1024 * 1024
ORDER = ("data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5", "test_batch", "batches.meta")
MEMBERS = {
    "batches.meta": (158, "f962466ef690d46b226450fb9aadc74ba4bc64a76aa526b5827fe4bc5c7125cb"),
    "data_batch_1": (31035704, "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd"),
    "data_batch_2": (31035320, "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8"),
    "data_batch_3": (31035999, "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9"),
    "data_batch_4": (31035696, "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b"),
    "data_batch_5": (31035623, "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154"),
    "test_batch": (31035526, "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"),
}
TOTAL_MEMBER_BYTES = sum(size for size, _ in MEMBERS.values())
DESTINATIONS = {
    "L06": ("CIFAR10", BASE),
    "L07": ("CIFAR10", BASE),
    "L08": ("CIFAR10", BASE),
    "L10": (BASE,),
    "L13": ("content", BASE),
}
ALL_LECTURES = tuple(DESTINATIONS)


class PrepareError(Exception):
    """Ожидаемая ошибка подготовки; выводится по-русски без traceback."""


def is_link_reparse(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    if getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return True
    return bool(getattr(path, "is_junction", lambda: False)())


def _abs(path: Path) -> Path:
    return Path(os.path.abspath(str(path)))


def _check_chain(path: Path, label: str) -> None:
    path = _abs(path)
    cur = Path(path.anchor)
    if is_link_reparse(cur):
        raise PrepareError(f"{label}: ссылка/reparse в пути: {cur}")
    for part in path.parts[1:]:
        cur = cur / part
        if is_link_reparse(cur):
            raise PrepareError(f"{label}: ссылка/reparse в пути: {cur}")


def _emit(progress, text: str) -> None:
    if callable(progress):
        try:
            progress(text)
        except Exception:
            pass


def _sha256_stream(stream) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(CHUNK), b""):
        h.update(chunk)
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as fh:
        return _sha256_stream(fh)


def _member_name(name: str) -> str:
    return f"{BASE}/{name}"


def _validate_tar(tf: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    expected = {_member_name(name): (name, MEMBERS[name][0], MEMBERS[name][1]) for name in ORDER}
    allowed_dirs = {BASE, BASE + "/"}
    readme = _member_name("readme.html")
    found: dict[str, tarfile.TarInfo] = {}
    try:
        for m in tf:
            if m.name in allowed_dirs and m.isdir():
                continue
            if m.name == readme:
                if not m.isfile():
                    raise PrepareError("неверный источник: readme.html не является обычным файлом")
                continue  # не извлекаем и не читаем
            item = expected.get(m.name)
            if item is None:
                raise PrepareError(f"неверный источник: неожиданный член архива {m.name!r}")
            if not m.isfile() or m.name in found:
                raise PrepareError(f"неверный источник: недопустимый или повторный член {m.name!r}")
            name, size, sha = item
            src = tf.extractfile(m)
            if src is None:
                raise PrepareError(f"неверный источник: не читается член {m.name!r}")
            h = hashlib.sha256()
            total = 0
            while True:
                chunk = src.read(CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > size:
                    raise PrepareError(f"неверный источник: член {name} больше ожидаемого размера {size}")
                h.update(chunk)
            if total != size or h.hexdigest() != sha:
                raise PrepareError(f"неверный источник: размер или SHA-256 члена {name} не совпал с ожидаемым")
            found[m.name] = m
    except PrepareError:
        raise
    except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
        raise PrepareError(f"неверный источник: повреждённый tar.gz ({exc})") from exc
    missing = [name for name in ORDER if _member_name(name) not in found]
    if missing:
        raise PrepareError("неверный источник: в архиве нет обязательных членов: " + ", ".join(missing))
    return found


def _dest_dir(root: Path, lecture: str) -> Path:
    return root.joinpath("storage", "live", lecture, *DESTINATIONS[lecture])


def _rel_dest(lecture: str) -> str:
    return "/".join(("storage", "live", lecture, *DESTINATIONS[lecture]))


def _path_conflicts(root: Path, dest_dir: Path) -> list[str]:
    issues = []
    try:
        rel = dest_dir.relative_to(root)
    except ValueError:
        return [f"{dest_dir}: путь вне корня проекта"]
    cur = root
    try:
        if is_link_reparse(cur):
            return [f"{cur}: ссылка/reparse в пути"]
    except OSError:
        pass
    for part in rel.parts:
        cur = cur / part
        if is_link_reparse(cur):
            issues.append(f"{cur}: ссылка/reparse в пути")
            return issues
        if cur.exists() and not cur.is_dir():
            issues.append(f"{cur}: существующий файл вместо каталога")
            return issues
    return issues


def _build_plan(root: Path, lectures: tuple[str, ...]) -> list[dict]:
    plans = []
    conflicts: list[str] = []
    for lecture in lectures:
        dest_dir = _dest_dir(root, lecture)
        path_issues = _path_conflicts(root, dest_dir)
        entries = []
        bytes_to_write = 0
        if path_issues:
            conflicts.extend(path_issues)
        else:
            for name in ORDER:
                size, sha = MEMBERS[name]
                target = dest_dir / name
                if is_link_reparse(target):
                    conflicts.append(f"{target}: ссылка/reparse в пути")
                elif target.exists():
                    if not target.is_file():
                        conflicts.append(f"{target}: существующий не-файл")
                    elif target.stat().st_size != size or _sha256_file(target) != sha:
                        conflicts.append(f"{target}: файл существует, но не совпадает с ожидаемым (размер/SHA-256)")
                    else:
                        entries.append({"name": name, "target": target, "size": size, "state": "ready"})
                else:
                    entries.append({"name": name, "target": target, "size": size, "state": "missing"})
                    bytes_to_write += size
        plans.append({"lecture": lecture, "dest_dir": dest_dir, "rel_dir": _rel_dest(lecture),
                      "entries": entries, "bytes_to_write": bytes_to_write})
    if conflicts:
        raise PrepareError("конфликт до первой записи:\n" + "\n".join(f"  - {item}" for item in conflicts))
    return plans


def _ensure_dir(root: Path, dest_dir: Path) -> None:
    cur = root
    if is_link_reparse(cur) or not cur.is_dir():
        raise PrepareError(f"небезопасный корень проекта: {cur}")
    for part in dest_dir.relative_to(root).parts:
        cur = cur / part
        if is_link_reparse(cur):
            raise PrepareError(f"ссылка/reparse в пути: {cur}")
        if cur.exists():
            if not cur.is_dir():
                raise PrepareError(f"конфликт: файл вместо каталога: {cur}")
            continue
        cur.mkdir()
        if is_link_reparse(cur):
            raise PrepareError(f"ссылка/reparse в пути: {cur}")


def _publish(tmp: Path, target: Path) -> bool:
    """Опубликовать без замены: hardlink или Windows rename без overwrite."""
    if is_link_reparse(target) or target.exists():
        return False
    try:
        os.link(tmp, target)
    except FileExistsError:
        return False
    except OSError:
        if os.name != "nt":
            raise
        try:
            os.rename(tmp, target)  # в Windows не заменяет существующий файл
        except FileExistsError:
            return False
        except OSError:
            if is_link_reparse(target) or target.exists():
                return False
            raise
    else:
        tmp.unlink(missing_ok=True)
    return True


def _copy_member_many(tf: tarfile.TarFile, info: tarfile.TarInfo, root: Path,
                      name: str, targets: list[tuple[Path, int, str]]) -> int:
    """Один раз распаковать член архива и записать его во все целевые лекции."""
    size, sha = MEMBERS[name]
    staged = []
    try:
        for target, tsize, tsha in targets:
            if tsize != size or tsha != sha:
                raise PrepareError(f"внутренняя ошибка ожиданий для {target}")
            _ensure_dir(root, target.parent)
            if is_link_reparse(target) or target.exists():
                raise PrepareError(f"конфликт во время установки: {target}")
            fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".part", dir=target.parent)
            tmp = Path(tmp_name)
            try:
                out = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                tmp.unlink(missing_ok=True)
                raise
            staged.append((tmp, out, target))
        src = tf.extractfile(info)
        if src is None:
            raise PrepareError(f"не удалось прочитать член архива {info.name}")
        h = hashlib.sha256()
        total = 0
        while True:
            chunk = src.read(CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > size:
                raise PrepareError(f"член {info.name} превысил ожидаемый размер")
            h.update(chunk)
            for _, out, _ in staged:
                out.write(chunk)
        if total != size or h.hexdigest() != sha:
            raise PrepareError(f"контрольная сумма/размер {info.name} изменились при копировании")
        for _, out, _ in staged:
            out.flush()
            os.fsync(out.fileno())
            out.close()
        for tmp, _, target in staged:
            if not _publish(tmp, target):
                raise PrepareError(f"конфликт при публикации без замены: {target}")
        return len(targets)
    finally:
        for tmp, out, _ in staged:
            try:
                if not out.closed:
                    out.close()
            except Exception:
                pass
            if tmp.exists():
                tmp.unlink(missing_ok=True)


def _install_members(tf: tarfile.TarFile, root: Path, pending: dict[str, list[tuple[Path, int, str]]]) -> tuple[int, int]:
    """Один последовательный проход по членам tar в порядке архива сразу для всех лекций."""
    full_names = {_member_name(name): name for name in ORDER}
    remaining = {name: list(targets) for name, targets in pending.items() if targets}
    created = written = 0
    for info in tf:
        name = full_names.get(info.name)
        if name is None or not remaining.get(name):
            continue
        targets = remaining.pop(name)
        created += _copy_member_many(tf, info, root, name, targets)
        written += len(targets) * MEMBERS[name][0]
    if remaining:
        raise PrepareError("в архиве не найдены ожидаемые члены: " + ", ".join(sorted(remaining)))
    return created, written


def prepare(archive: Path, lectures: tuple[str, ...], install: bool, *,
            root: Path | None = None, progress=None) -> dict:
    archive = _abs(archive)
    _check_chain(archive, "архив")
    root = _abs(Path(root) if root is not None else ROOT)
    _check_chain(root, "корень проекта")
    try:
        fh = open(archive, "rb")
    except FileNotFoundError as exc:
        raise PrepareError(f"архив не найден: {archive}") from exc
    with fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise PrepareError(f"неверный источник: не обычный файл: {archive}")
        if st.st_size != ARCHIVE_SIZE:
            raise PrepareError(
                f"неверный источник: размер {st.st_size} байт, ожидается {ARCHIVE_SIZE} байт"
            )
        _emit(progress, "Проверка SHA-256 архива…")
        digest = _sha256_stream(fh)
        if digest != ARCHIVE_SHA256:
            raise PrepareError(
                f"неверный источник: SHA-256 {digest} не совпадает с ожидаемым {ARCHIVE_SHA256}"
            )
        fh.seek(0)
        _emit(progress, "Проверка состава архива и семи файлов…")
        try:
            tf = tarfile.open(fileobj=fh, mode="r:gz")
        except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
            raise PrepareError(f"неверный источник: повреждённый tar.gz ({exc})") from exc
        with tf:
            _validate_tar(tf)
        _emit(progress, "Проверка целевых папок…")
        plans = _build_plan(root, lectures)
        created = 0
        written = 0
        skipped = sum(1 for plan in plans for e in plan["entries"] if e["state"] == "ready")
        if install:
            pending: dict[str, list[tuple[Path, int, str]]] = {}
            for plan in plans:
                for entry in plan["entries"]:
                    if entry["state"] == "missing":
                        pending.setdefault(entry["name"], []).append((entry["target"], entry["size"], MEMBERS[entry["name"]][1]))
            if pending:
                _emit(progress, "Установка проверенных файлов…")
                fh.seek(0)
                try:
                    tf_install = tarfile.open(fileobj=fh, mode="r:gz")
                except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
                    raise PrepareError(f"неверный источник: повреждённый tar.gz ({exc})") from exc
                with tf_install:
                    created, written = _install_members(tf_install, root, pending)
    return {
        "mode": "install" if install else "preview",
        "archive": str(archive),
        "archive_size": ARCHIVE_SIZE,
        "archive_sha256": ARCHIVE_SHA256,
        "lectures": list(lectures),
        "plans": plans,
        "planned_files": sum(1 for p in plans for e in p["entries"] if e["state"] == "missing"),
        "planned_bytes": sum(p["bytes_to_write"] for p in plans),
        "created_files": created,
        "written_bytes": written,
        "skipped_files": skipped,
    }


def format_report(report: dict) -> str:
    mode = report["mode"]
    lines = [
        "Режим: " + ("установка (--install)" if mode == "install" else "предпросмотр (без записи; для установки добавьте --install)"),
        f"Архив: {report['archive']} — {report['archive_size']} байт, SHA-256 совпал с ожидаемым",
    ]
    for plan in report["plans"]:
        if mode == "install":
            created = sum(1 for e in plan["entries"] if e["state"] == "missing")
            nbytes = plan["bytes_to_write"]
            prefix = f"создано {created} файлов, {nbytes} байт"
        else:
            created = sum(1 for e in plan["entries"] if e["state"] == "missing")
            nbytes = plan["bytes_to_write"]
            prefix = f"создать {created} файлов, {nbytes} байт"
        lines.append(f"{plan['lecture']}: {prefix} -> {plan['rel_dir']}")
        if plan["lecture"] == "L06":
            lines.append("L06: это CIFAR10/cifar-10-batches-py для torchvision.datasets.CIFAR10, НЕ бинарный cifar-10-binary.tar.gz для обучения L06.")
    if mode == "install":
        lines.append(
            f"Итого: создано {report['created_files']} файлов, {report['written_bytes']} байт; "
            f"уже готово (пропущено) {report['skipped_files']} файлов."
        )
        lines.append("Результат: установка завершена.")
    else:
        lines.append(
            f"Итого: создать {report['planned_files']} файлов, {report['planned_bytes']} байт; "
            f"уже готово {report['skipped_files']} файлов."
        )
        lines.append("Результат: предпросмотр, запись не выполнялась.")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Подготовить CIFAR-10 Python (torchvision CIFAR10) в storage/live; по умолчанию предпросмотр.",
        allow_abbrev=False,
    )
    parser.add_argument("--archive", required=True, type=Path, help="локальный официальный cifar-10-python.tar.gz")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lectures", nargs="+", type=str.upper, choices=ALL_LECTURES, metavar="Lxx",
                       help="лекции: L06 L07 L08 L10 L13")
    group.add_argument("--all", action="store_true", help="все пять лекций: L06 L07 L08 L10 L13")
    parser.add_argument("--install", action="store_true", help="явно установить файлы (без флага только предпросмотр)")
    args = parser.parse_args(argv)
    lectures = ALL_LECTURES if args.all else tuple(dict.fromkeys(args.lectures))
    try:
        report = prepare(args.archive, lectures, args.install)
    except (PrepareError, OSError, tarfile.TarError, EOFError, zlib.error) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
