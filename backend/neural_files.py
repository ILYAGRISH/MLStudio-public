"""Атомарная публикация весов и отчётов, пока интерфейс читает предыдущую версию."""
import os
import tempfile
import time
from contextlib import suppress


def atomic_save(path, writer):
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        # На Windows открытый читателем result.json временно запрещает os.replace.
        # Повторяем только публикацию: не пересчитываем эпоху и не удаляем старый файл.
        for delay in (.005, .01, .02, .04, .08, .16, .32):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                time.sleep(delay)
        os.replace(temporary, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(temporary)
        raise
