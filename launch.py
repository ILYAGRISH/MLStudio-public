import argparse
import threading
import time
import webbrowser
from pathlib import Path
from urllib.request import urlopen

import uvicorn

PORT = 18765
URL = f"http://127.0.0.1:{PORT}/"
STOP_REQUEST = Path(__file__).resolve().parent / "storage" / "stop.request"


def running():
    try:
        with urlopen(URL, timeout=1) as response:
            return b"<title>ML Studio" in response.read(1024)
    except OSError:
        return False


def watch(server, open_browser, finished):
    while not finished.wait(0.4):
        if STOP_REQUEST.exists():
            server.should_exit = True
            return
        if open_browser and server.started:
            webbrowser.open(URL)
            open_browser = False


def stop():
    if not running() and not STOP_REQUEST.exists():
        print("ML Studio не запущена.")
        return 0
    STOP_REQUEST.parent.mkdir(exist_ok=True)
    STOP_REQUEST.touch()
    print("Останавливаем ML Studio…", flush=True)
    # Порт закрывается до завершения фоновых заданий. Ждём выхода из server.run().
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if not STOP_REQUEST.exists() and not running():
            print("ML Studio остановлена.")
            return 0
        time.sleep(0.2)
    STOP_REQUEST.unlink(missing_ok=True)
    print("Остановка не подтверждена. Если сервер запущен напрямую через Uvicorn, нажмите Ctrl+C в его окне.")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.stop:
        raise SystemExit(stop())
    if running():
        if not args.no_browser:
            webbrowser.open(URL)
    else:
        STOP_REQUEST.unlink(missing_ok=True)
        server = uvicorn.Server(uvicorn.Config("backend.app:app", host="127.0.0.1", port=PORT))
        finished = threading.Event()
        threading.Thread(target=watch, args=(server, not args.no_browser, finished), daemon=True).start()
        try:
            server.run()
        finally:
            finished.set()
            STOP_REQUEST.unlink(missing_ok=True)
