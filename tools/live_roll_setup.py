"""Diagnostics for the shared .venv-live used by L01-L15.

Read-only: reads requirements-live-roll*.txt and installed package metadata,
never installs packages, never downloads data/models and never calls the network.

Usage:
    .\\.venv-live\\Scripts\\python.exe -X utf8 -m tools.live_roll_setup
    .\\.venv-live\\Scripts\\python.exe -X utf8 -m tools.live_roll_setup --group l10
    .\\.venv-live\\Scripts\\python.exe -X utf8 -m tools.live_roll_setup --group l06-start
    .\\.venv-live\\Scripts\\python.exe -X utf8 -m tools.live_roll_setup --require base
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

try:
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name
except ImportError:  # packaging comes with ipykernel; usually installed by the base
    raise SystemExit("Не найден packaging. Сначала выполните install-live-roll.bat")

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-live"
KERNEL_SPEC = VENV / "share/jupyter/kernels/python3/kernel.json"
BASE_FILE = "requirements-live-roll.txt"
GROUPS = {
    "torch": "requirements-live-roll-torch.txt",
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
ALIASES = {
    "base": BASE_FILE,
    "l05": "vision", "l06": "vision", "l07": "vision", "l08": "vision",
    "l12": "vision",
}
# Import names for the core modules we can safely check without importing them.
CORE_MODULES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "pillow": "PIL",
    "ipykernel": "ipykernel",
}
IMPORT_NAMES = {
    **CORE_MODULES,
    "torch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
    "imbalanced-learn": "imblearn",
    "mlxtend": "mlxtend",
    "phik": "phik",
    "boruta": "boruta",
    "umap-learn": "umap",
    "moviepy": "moviepy",
    "gymnasium": "gymnasium",
    "pygame-ce": "pygame",
    "torch-geometric": "torch_geometric",
    "torchmetrics": "torchmetrics",
    "torcheval": "torcheval",
    "timm": "timm",
    "lightning": "lightning",
    "lion-pytorch": "lion_pytorch",
    "scikit-image": "skimage",
    "opencv-python": "cv2",
    "opencv-python-headless": "cv2",
    "openai-clip": "clip",
    "segment-anything": "segment_anything",
    "segmentation-models-pytorch": "segmentation_models_pytorch",
    "grad-cam": "pytorch_grad_cam",
    "pycocotools": "pycocotools",
    "sentence-transformers": "sentence_transformers",
    "bert-score": "bert_score",
    "huggingface-hub": "huggingface_hub",
    "diffusers": "diffusers",
    "transformers": "transformers",
    "datasets": "datasets",
    "accelerate": "accelerate",
    "peft": "peft",
    "statsforecast": "statsforecast",
    "statsmodels": "statsmodels",
    "nltk": "nltk",
    "albumentations": "albumentations",
}


def parse_requirements(filename: str, seen: set[str] | None = None) -> list[str]:
    """Return requirement lines from a file, following nested -r includes."""
    seen = seen if seen is not None else set()
    path = ROOT / filename
    if filename in seen or not path.exists():
        return []
    seen.add(filename)
    result: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith(("-r ", "--requirement ")):
            nested = line.split(None, 1)[1].strip()
            result.extend(parse_requirements(nested, seen))
        elif not line.startswith("-"):
            result.append(line)
    return result


def installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            versions[canonicalize_name(name)] = dist.version
    return versions


def check_file(filename: str, versions: dict[str, str]) -> tuple[list[str], list[str]]:
    """Return (problems, warnings) for a requirements file."""
    problems: list[str] = []
    warnings: list[str] = []
    for line in parse_requirements(filename):
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            problems.append(f"некорректное требование: {line}")
            continue
        name = canonicalize_name(requirement.name)
        version = versions.get(name)
        if version is None:
            problems.append(f"нет {line}")
            continue
        if not requirement.specifier.contains(version, prereleases=True):
            problems.append(f"{name}: установлен {version}, нужен {line}")
        module = IMPORT_NAMES.get(name)
        if module and importlib.util.find_spec(module) is None:
            warnings.append(f"{name}: метаданные есть, но модуль {module} не импортируется")
    return problems, warnings


def check_group(group: str, versions: dict[str, str]) -> tuple[list[str], list[str]]:
    filename = BASE_FILE if group == "base" else GROUPS[group]
    problems, warnings = check_file(filename, versions)
    if group == "base" and not KERNEL_SPEC.is_file():
        problems.append("нет kernelspec .venv-live/share/jupyter/kernels/python3/kernel.json")
    return problems, warnings


def canonical_group(name: str) -> str:
    key = name.lower()
    if key == "base":
        return "base"
    key = ALIASES.get(key, key)
    return key if key in GROUPS else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", default=[],
                        help="показать только группу (base, torch, l06-start, l04, vision (l05-l08/l12), l09, l10, l11, l13, l14, l15)")
    parser.add_argument("--require", action="append", default=[],
                        help="вернуть код 1, если группа не готова (можно несколько)")
    parser.add_argument("--no-torch-probe", action="store_true",
                        help="не импортировать torch (без проверки CUDA)")
    args = parser.parse_args()

    versions = installed_versions()
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    prefix = Path(sys.prefix).resolve()
    if prefix == VENV.resolve():
        print("Окружение: .venv-live")
    else:
        print(f"Внимание: запущено не из .venv-live (sys.prefix={prefix})")
    print(f"Ядро Jupyter: {'да' if KERNEL_SPEC.is_file() else 'нет файла share/jupyter/kernels/python3/kernel.json'}")

    torch_version = versions.get("torch")
    if torch_version:
        extra = ""
        if not args.no_torch_probe:
            try:
                import torch  # noqa: PLC0415
                extra = f"; cuda={torch.cuda.is_available()}"
                torch_version = getattr(torch, "__version__", torch_version)
            except Exception as exc:  # pragma: no cover - diagnostic only
                extra = f"; импорт не удался: {type(exc).__name__}: {exc}"
        print(f"torch: {torch_version}{extra}")
    else:
        print("torch: не установлен (для первого примера L06: .\\install-live-roll.bat l06-start; опционально: .\\install-live-roll.bat torch)")
    print(f"torchvision: {versions.get('torchvision', 'не установлен')}")
    print(f"numpy: {versions.get('numpy', 'нет')}; scikit-learn: {versions.get('scikit-learn', 'нет')}")

    requested = args.group or ["base", *GROUPS]
    print("\nГотовность групп:")
    ready: dict[str, bool] = {}
    for item in requested:
        group = canonical_group(item)
        if not group:
            print(f"  {item}: неизвестная группа")
            continue
        problems, warnings = check_group(group, versions)
        ready[group] = not problems
        if problems:
            preview = "; ".join(problems[:4])
            if len(problems) > 4:
                preview += f" ... (+{len(problems) - 4})"
            print(f"  {group:6} НЕТ: {preview}")
        else:
            print(f"  {group:6} OK")
        for warning in warnings[:4]:
            print(f"         ! {warning}")
        if group == "l06-start":
            print("         Для первого примера L06 (ячейки №8–14) веса скачиваются отдельно:")
            print(r"         .\.venv\Scripts\python.exe -m tools.live_assets L06 --fetch 2layer.pt")

    print("\nКоманды (PowerShell, из корня репозитория):")
    for command in (
        r".\install-live-roll.bat",
        r".\install-live-roll.bat torch",
        r".\install-live-roll.bat l06-start",
        r".\install-live-roll.bat l04",
        r".\install-live-roll.bat vision",
        r".\install-live-roll.bat l09",
        r".\install-live-roll.bat l10",
        r".\install-live-roll.bat l11",
        r".\install-live-roll.bat l13",
        r".\install-live-roll.bat l14",
        r".\install-live-roll.bat l15",
        r".\.venv-live\Scripts\python.exe -X utf8 -m tools.live_roll_setup",
    ):
        print(f"  {command}")

    failed = False
    for item in args.require:
        group = canonical_group(item)
        if not group:
            print(f"Неизвестная группа для --require: {item}")
            failed = True
            continue
        if group not in ready:
            problems, _ = check_group(group, versions)
            ready[group] = not problems
        if not ready[group]:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
