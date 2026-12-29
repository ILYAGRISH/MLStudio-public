"""Stable Diffusion 1.5: pinned FP16 pipeline, including the safety checker."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REV = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
ROOT = Path(__file__).resolve().parents[1] / "storage/weights/sd15"
BASE = f"https://huggingface.co/{REPO}"
FILES = """model_index.json feature_extractor/preprocessor_config.json scheduler/scheduler_config.json
tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json
text_encoder/config.json unet/config.json vae/config.json safety_checker/config.json
text_encoder/model.fp16.safetensors vae/diffusion_pytorch_model.fp16.safetensors
safety_checker/model.fp16.safetensors unet/diffusion_pytorch_model.fp16.safetensors""".split()


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    with path.open("rb") as f:
        if "lfs" in spec:
            return hashlib.file_digest(f, "sha256").hexdigest() == spec["lfs"]["sha256"]
        return hashlib.sha1(f"blob {spec['size']}\0".encode() + f.read()).hexdigest() == spec["blobId"]


def fetch(name, spec):
    target = ROOT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid(target, spec):
        return
    part = target.with_suffix(target.suffix + ".part")
    size = spec["size"]
    print(name, size, flush=True)
    if part.exists() and part.stat().st_size >= size:
        part.unlink()
    while (start := part.stat().st_size if part.exists() else 0) < size:
        end = min(start + 32*1024**2, size) - 1
        for attempt in range(4):
            try:
                url = f"{BASE}/resolve/{REV}/{name}"
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status == 206 and response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError("Неверный диапазон")
                    chunk = response.read(end-start+2)
                    if len(chunk) != end-start+1:
                        raise OSError(f"Не удалось получить блок {start}…{end}")
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        with part.open("ab") as out:
            out.write(chunk)
    if not valid(part, spec):
        part.unlink()
        raise ValueError(f"{name}: контрольная сумма не совпадает.")
    part.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    manifest = ROOT / "source.json"
    if parser.parse_args().offline:
        info = json.loads(manifest.read_bytes())
        if info["revision"] != REV or not all(valid(ROOT / name, info["files"][name]) for name in FILES):
            raise ValueError("Проверьте локальную копию модели.")
    else:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true", timeout=30) as r:
            meta = json.load(r)
        if meta["sha"] != REV:
            raise ValueError("Версия модели изменилась.")
        files = {f["rfilename"]: f for f in meta["siblings"] if f["rfilename"] in FILES}
        for name in FILES:
            fetch(name, files[name])
        manifest.write_text(json.dumps(dict(source=BASE, revision=REV, files=files), indent=2), encoding="utf8")
    print("OK Stable Diffusion 1.5")


if __name__ == "__main__":
    main()
