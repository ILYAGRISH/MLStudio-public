"""On-demand overview of local resources for AI settings."""
import csv
import subprocess
from threading import Lock
from time import monotonic

import psutil

guard = Lock()
cached = None
sampled_at = 0


def nvidia_usage():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf8", errors="replace", check=True,
            timeout=2, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 4:
            continue
        name, load, used, total = (field.strip() for field in row)
        gpus.append({
            "name": name,
            "percent": int(load) if load.isascii() and load.isdigit() else None,
            "used_mib": int(used) if used.isascii() and used.isdigit() else None,
            "total_mib": int(total) if total.isascii() and total.isdigit() else None,
        })
    return gpus


def sample():
    global cached, sampled_at
    with guard:
        if cached is None or monotonic() - sampled_at >= 2:
            cpu = psutil.cpu_percent(interval=.15)
            ram = psutil.virtual_memory()
            cached = {
                "cpu": cpu,
                "ram": {"percent": ram.percent, "used": ram.total - ram.available, "total": ram.total},
                "gpus": nvidia_usage(),
            }
            sampled_at = monotonic()
        return cached
