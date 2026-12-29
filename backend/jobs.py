"""One FIFO for tuning. The regular interactive worker remains available."""
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from threading import RLock, Timer
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException


class SearchQueue:
    def __init__(self, root, python):
        self.root, self.python = root, python
        self.directory = root / "storage" / "jobs"
        self.guard = RLock()
        self.active = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.jobs = {}
        for path in sorted(self.directory.glob("*/status.json")):
            folder_id = path.parent.name
            if not re.fullmatch(r"[0-9a-f]{32}", folder_id):
                continue
            try:
                text = path.read_text(encoding="utf8")
            except OSError:
                continue
            try:
                job = json.loads(text)
            except (json.JSONDecodeError, ValueError):
                continue
            if (not isinstance(job, dict) or job.get("id") != folder_id
                    or not isinstance(job.get("config"), dict)
                    or not isinstance(job.get("status"), str)
                    or not isinstance(job.get("trials"), list)
                    or not isinstance(job.get("total"), int)
                    or not isinstance(job.get("date"), str)):
                continue
            self.jobs[folder_id] = job
            if job["status"] in ("queued", "running", "finalizing"):
                try:
                    self.update(job, status="cancelled", error="Сервер был остановлен.")
                except (OSError, ValueError, TypeError, KeyError):
                    self.jobs.pop(folder_id, None)

    def folder(self, job):
        return self.directory / job["id"]

    def update(self, job, **fields):
        job.update(fields)
        path = self.folder(job) / "status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, allow_nan=False), encoding="utf8")
        tmp.replace(path)

    def get(self, key):
        with self.guard:
            if key not in self.jobs:
                raise HTTPException(404, "Задание не найдено.")
            return deepcopy(self.jobs[key])

    def history(self):
        with self.guard:
            result = []
            for j in sorted(self.jobs.values(), key=lambda j: j["date"], reverse=True):
                item = dict(id=j["id"], date=j["date"], config=j["config"], status=j["status"],
                            completed=len(j["trials"]), total=j["total"], error=j.get("error"))
                if j.get("task_id"):
                    item["task_id"] = j["task_id"]
                result.append(item)
            return result

    def submit(self, config, task_id=None):
        with self.guard:
            job = dict(id=uuid4().hex, config=config, status="queued", trials=[], seconds=0,
                       total=config["tuning"]["trials"], date=datetime.now().isoformat())
            if task_id is not None:
                job["task_id"] = task_id
            self.folder(job).mkdir(parents=True)
            self.jobs[job["id"]] = job
            self.update(job)
            self.pool.submit(self.run, job)
            return self.get(job["id"])

    def select(self, key, index):
        with self.guard:
            self.get(key)
            job = self.jobs[key]
            if (job["status"] not in ("ready", "cancelled", "timeout", "error")
                    or job.get("selected") is not None or not 0 <= index < len(job["trials"])):
                raise HTTPException(409, "Выберите завершённую попытку до финального теста.")
            self.update(job, selected=index, status="queued", error=None)
            self.pool.submit(self.run, job)
            return self.get(key)

    def cancel(self, key, reason="cancelled"):
        with self.guard:
            self.get(key)
            job = self.jobs[key]
            if job["status"] not in ("queued", "running", "finalizing"):
                return self.get(key)
            if self.active and self.active[0] == key:
                _, process, start = self.active
                if process.poll() is None:
                    if os.name == "nt":  # terminate the venv launcher and its Python child
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
                    else:
                        process.terminate()
                if job["status"] == "running":
                    job["seconds"] = monotonic() - start
            self.update(job, status=reason)
            return self.get(key)

    def run(self, job):
        timer = None
        process = None
        folder = self.folder(job)
        final = job.get("selected") is not None
        try:
            with self.guard:
                if job["status"] != "queued":
                    return
                self.update(job, status="finalizing" if final else "running")
                with (folder / "error.log").open("ab") as log:
                    process = subprocess.Popen(
                        [self.python, "-X", "utf8", "-m", "backend.search_worker", job["id"]],
                        cwd=self.root, stdout=subprocess.PIPE, stderr=log, encoding="utf8")
                start = monotonic()
                self.active = (job["id"], process, start)
                if not final:
                    timer = Timer(job["config"]["tuning"]["timeout"], self.cancel, (job["id"], "timeout"))
                    timer.start()
            done = False
            for line in process.stdout:
                with self.guard:
                    if job["status"] not in ("running", "finalizing"):
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise ValueError(event["error"])
                    if "trial" in event:
                        job["trials"].append(event.pop("trial"))
                    done = event.pop("done", False)
                    if not final:
                        event["seconds"] = monotonic() - start
                    self.update(job, **event)
                    if done and timer:
                        timer.cancel()
            process.wait()
            with self.guard:
                if job["status"] in ("running", "finalizing"):
                    if not done or process.returncode:
                        raise ValueError("Расчёт прерван. Проверьте журнал ошибок.")
                    self.update(job, status="complete" if final else "ready")
        except Exception as exc:
            with self.guard:
                if job["status"] in ("running", "finalizing", "queued"):
                    self.update(job, status="error", error=str(exc))
        finally:
            if timer:
                timer.cancel()
            if process:
                process.stdout.close()
                process.wait()
            with self.guard:
                self.active = None

    def close(self):
        with self.guard:
            for key in self.jobs:
                self.cancel(key)
        self.pool.shutdown(wait=True, cancel_futures=True)
