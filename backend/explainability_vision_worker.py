"""L14: настоящие объяснения ResNet-18 для 3 фото COCO (процесс .venv-nn).

Запуск (из корня проекта, cwd = корень):
    .venv-nn\\Scripts\\python.exe -X utf8 -m backend.explainability_vision_worker

Процесс читает JSON-запрос из stdin и печатает JSON-ответ в stdout:
    {"example": 448263|60855|435206,
     "method": "saliency"|"smoothgrad"|"ig"|"cam"|"campp",
     "target": null | 0..999, "steps": null | 1..300}

Модель: torchvision ResNet-18 с официальными весами ImageNet-1K
(ResNet18_Weights.IMAGENET1K_V1), загруженными из локального проверенного файла
storage/weights/resnet18-f37072fd.pth. Размер и SHA-256 сверяются до
torch.load; сеть во время запроса не используется.

Вход модели и кадр для показа:
  * фото COCO -> Resize(256, bilinear, antialias) -> CenterCrop(224) -> RGB;
  * original — кадр 224×224, который реально видит сеть (после геометрии, до
    нормализации);
  * x = (raw - mean) / std — вход сети (ImageNet mean/std, как в
    ResNet18_Weights.IMAGENET1K_V1.transforms());
  * тепловая карта накладывается на тот же кадр 224×224, поэтому пиксели
    объяснения и картинки original совпадают.

Все методы объясняют логит целевого класса f_c(x) (до softmax). target по
умолчанию — argmax; targets — топ-5 ImageNet по softmax.

Соглашения методов (heat — карта 224×224 в [0,1] для наложения на кадр):
  * saliency (Vanilla Gradient, Simonyan et al. 2014): g = ∂f_c/∂x;
    G = Σ_channel |g|; нормировка min-max с отсечением по 99-му процентилю
    (как grad_to_image / VisualizeImageGrayscale в L14).
  * smoothgrad (Smilkov et al. 2017, вариант L14/PAIR): n зашумлённых копий
    «сырого» входа r ∈ [0,1]^(3×224×224): r_k = r + ε_k,
    ε_k ~ N(0, σ²), σ = NOISE_LEVEL · (max(r) − min(r)); шум не обрезается;
    к r_k применяется та же нормализация, что и к x; градиенты считаются по
    нормализованному входу модели (как в call_model_function из L14);
    усредняем модули: S = (1/n) Σ_k |∂f_c/∂x_k|; G = Σ_channel S; нормировка
    по 99-му процентилю. Настройки: NOISE_LEVEL = 0.15 (stdev_spread из PAIR),
    n = steps, а без steps — SMOOTHGRAD_SAMPLES = 24; шум генерирует
    CPU torch.Generator с фиксированным seed SMOOTHGRAD_SEED = 0, поэтому при
    тех же example/target/steps карта воспроизводится.
  * ig (Integrated Gradients, Sundararajan et al. 2017): базовая точка x' —
    чёрное изображение (пиксели RGB = 0) после той же нормализации:
    x' = −mean/std. Путь x(α) = x' + α(x − x'), α_k = k/m, k = 0..m
    (составная формула трапеций на m = steps отрезках, по умолчанию 50):
    avg = (1/m) · [ ½·g(x(0)) + Σ_{k=1}^{m-1} g(x(k/m)) + ½·g(x(1)) ],
    где g(x) = ∂f_c/∂x. A = (x − x') ⊙ avg. Так как x − x' = r/std, а
    r' = 0, A совпадает с атрибуцией IG в пиксельном пространстве (градиенты
    по r, а не по нормированному входу).
    G = Σ_channel |A|; нормировка по 99-му процентилю.
    convergence — невязка полноты |Σ A − (f_c(x) − f_c(x'))| в единицах логита
    целевого класса; для остальных методов convergence = null.
  * cam (Grad-CAM, Selvaraju et al. 2017): A — выход model.layer4 (512×7×7,
    после ReLU), g = ∂f_c/∂A; α_k = (1/(H·W)) Σ_ij g_kij;
    L = ReLU(Σ_k α_k A_k); билинейный апскейл до 224×224; min-max в [0,1]
    (после ReLU минимум 0).
  * campp (Grad-CAM++, Chattopadhay et al., 2018): общепринятая приближённая
    реализация (pytorch-grad-cam, формула 19): старшие производные заменены
    степенями первого градиента g = ∂f_c/∂A; α_kij = g²_kij /
    (2g²_kij + (Σ_ab A_kab)·g³_kij + EPS), α_kij = 0 при g_kij = 0;
    w_k = Σ_ij ReLU(g_kij)·α_kij; L = ReLU(Σ_k w_k A_k); тот же апскейл и
    нормировка. EPS = 1e-6. Это не точные вторые и третьи производные:
    приближение проверено на практике и совпадает с эталонной реализацией
    pytorch-grad-cam.

Наложение: палитра jet, alpha-смешивание 0.45; original и overlay — PNG
data URL 224×224. Ошибки запроса/состояния возвращаются как {"error": ...}.
"""
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from tools.download_coco11 import DATASET_DIR, PHOTO_FILES
from tools.download_explainability import EXAMPLES, WEIGHTS, WEIGHTS_SHA256, WEIGHTS_SIZE

# Детерминированные свёртки cuDNN: один и тот же запрос (и фиксированный seed
# SmoothGrad) даёт побитно одинаковые карты на одном устройстве.
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

CATEGORIES = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
RESIZE = 256
CROP = 224
METHODS = ("saliency", "smoothgrad", "ig", "cam", "campp")
DEFAULT_IG_STEPS = 50
SMOOTHGRAD_SAMPLES = 24
SMOOTHGRAD_NOISE = 0.15
SMOOTHGRAD_SEED = 0
CAM_EPS = 1e-6
TOP_K = 5
OVERLAY_ALPHA = 0.45
MAX_PIXELS = 24_000_000
JET_STOPS = (
    (0.0, (0, 0, 128)),
    (0.125, (0, 0, 255)),
    (0.375, (0, 255, 255)),
    (0.625, (255, 255, 0)),
    (0.875, (255, 0, 0)),
    (1.0, (128, 0, 0)),
)
DOWNLOAD_HINT = (
    "Запустите .venv\\Scripts\\python.exe -X utf8 -m tools.download_explainability."
)


class RequestError(ValueError):
    """Ошибка запроса или состояния, которую можно показать пользователю."""


def validate(payload):
    if not isinstance(payload, dict):
        raise RequestError("Ожидается JSON-объект запроса.")
    example = payload.get("example")
    if isinstance(example, bool) or not isinstance(example, int) or example not in EXAMPLES:
        raise RequestError("Выберите один из примеров COCO: 448263, 60855 или 435206.")
    method = payload.get("method")
    if method not in METHODS:
        raise RequestError("Метод: saliency, smoothgrad, ig, cam или campp.")
    target = payload.get("target")
    if target is not None and (
        isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < 1000
    ):
        raise RequestError("target — номер класса ImageNet от 0 до 999.")
    steps = payload.get("steps")
    if steps is not None and (
        isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 300
    ):
        raise RequestError("steps — целое число от 1 до 300.")
    return example, method, target, steps


def load_model(weights, digest, size, device):
    path = Path(weights)
    if not path.is_file():
        raise RequestError("Нет весов ResNet-18. " + DOWNLOAD_HINT)
    if path.stat().st_size != size:
        raise RequestError("Файл весов ResNet-18 повреждён. " + DOWNLOAD_HINT)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise RequestError("Контрольная сумма весов ResNet-18 не совпадает. " + DOWNLOAD_HINT)
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RequestError("Файл весов ResNet-18 имеет неверный формат. " + DOWNLOAD_HINT)
    model = resnet18(weights=None)
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, ValueError, KeyError) as exc:
        raise RequestError("Файл весов не подходит для ResNet-18. " + DOWNLOAD_HINT) from exc
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval().to(device)


def load_view(example, dataset_dir=DATASET_DIR):
    path = Path(dataset_dir) / PHOTO_FILES[example]["name"]
    if not path.is_file():
        raise RequestError("Фотография COCO не загружена. " + DOWNLOAD_HINT)
    geometry = transforms.Compose([
        transforms.Resize(
            RESIZE,
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        ),
        transforms.CenterCrop(CROP),
    ])
    try:
        with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "is_animated", False):
                raise RequestError("Нужна статическая фотография до 24 Мп.")
            view = geometry(ImageOps.exif_transpose(image).convert("RGB"))
    except RequestError:
        raise
    except (OSError, SyntaxError, Image.DecompressionBombError, ValueError) as exc:
        raise RequestError("Не удалось прочитать фотографию COCO.") from exc
    if view.size != (CROP, CROP):
        raise RequestError("Не удалось привести фотографию к 224×224.")
    return view


def input_gradient(model, point, target):
    """Градиент логита target по входу сети (в нормализованных координатах)."""
    x = point.detach().clone().requires_grad_(True)
    logits = model(x)
    grad, = torch.autograd.grad(logits[0, target], x)
    return grad.detach()


def pixel_magnitude(attribution):
    """Карта 224×224 из атрибуции (3×224×224): сумма модулей по трём каналам (L1)."""
    return attribution.abs().sum(dim=0)


def smoothgrad_attribution(model, raw, target, steps):
    """SmoothGrad: среднее |∂f_c/∂x_k| по зашумлённым копиям «сырого» входа."""
    samples = steps or SMOOTHGRAD_SAMPLES
    stdev = SMOOTHGRAD_NOISE * float((raw.max() - raw.min()).item())
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SMOOTHGRAD_SEED)
    total = torch.zeros_like(raw[0])
    for _ in range(samples):
        noise = torch.randn(raw.shape, generator=generator, dtype=torch.float32)
        noisy_raw = raw + noise.to(device=raw.device, dtype=raw.dtype) * stdev
        noisy = transforms.functional.normalize(noisy_raw, MEAN, STD)
        total += input_gradient(model, noisy, target)[0].abs()
    return total / samples


def integrated_gradients(model, raw, x, target, steps):
    """IG от чёрного изображения по составной формуле трапеций.

    Возвращает (атрибуция 3×224×224 в пиксельном пространстве, невязка полноты).
    """
    count = steps or DEFAULT_IG_STEPS
    baseline = transforms.functional.normalize(torch.zeros_like(raw), MEAN, STD)
    difference = x - baseline
    total = torch.zeros_like(x)
    for k in range(count + 1):
        point = baseline + (k / count) * difference
        weight = 0.5 if k in (0, count) else 1.0
        total += weight * input_gradient(model, point, target)
    average = total / count
    attribution = (difference * average)[0]
    with torch.no_grad():
        output = float(model(x)[0, target].item())
        baseline_output = float(model(baseline)[0, target].item())
    residual = abs(float(attribution.sum().item()) - (output - baseline_output))
    return attribution, residual


def class_activation(model, x, target, plusplus):
    """Grad-CAM / Grad-CAM++ по активациям model.layer4 (512×7×7)."""
    captured = {}

    def hook(module, inputs, output):
        captured["activation"] = output

    handle = model.layer4.register_forward_hook(hook)
    try:
        x_in = x.detach().clone().requires_grad_(True)
        logits = model(x_in)
        activation = captured.get("activation")
        if activation is None:
            raise RuntimeError("Не удалось получить активации layer4.")
        grads, = torch.autograd.grad(logits[0, target], activation)
    finally:
        handle.remove()
    activation = activation.detach()
    grads = grads.detach()
    if plusplus:
        # Grad-CAM++: общепринятое приближение (pytorch-grad-cam, формула 19):
        # α_kij = g² / (2g² + (Σ_ab A_kab)·g³ + EPS) при g ≠ 0, иначе 0.
        squared = grads * grads
        cubed = squared * grads
        channel_sum = activation.sum(dim=(2, 3), keepdim=True)
        alpha = squared / (2 * squared + channel_sum * cubed + CAM_EPS)
        alpha = torch.where(grads != 0, alpha, torch.zeros_like(alpha))
        weights = (F.relu(grads) * alpha).sum(dim=(2, 3), keepdim=True)
    else:
        # Grad-CAM: α_k = (1/(H·W)) Σ_ij ∂f_c/∂A_kij.
        weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(CROP, CROP), mode="bilinear", align_corners=False)
    return cam[0, 0]


def grayscale_heat(values, percentile=99.0):
    """Нормировка карты атрибуций: min-max с отсечением по 99-му процентилю."""
    values = values.detach().float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Карта внимания содержит нечисловые значения.")
    low = float(values.min())
    peak = float(values.max())
    high = float(np.percentile(values, percentile))
    if high <= low:
        if peak <= 0:
            return np.zeros_like(values, dtype=np.float32)
        return np.clip(values / peak, 0.0, 1.0).astype(np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def activation_heat(values):
    """Нормировка карты CAM (после ReLU): min-max в [0,1]."""
    values = values.detach().float().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Карта внимания содержит нечисловые значения.")
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def jet(heat):
    """Палитра jet без matplotlib: heat[H×W] в [0,1] -> uint8 RGB."""
    stops = np.array([stop for stop, _ in JET_STOPS], dtype=np.float32)
    colors = np.array([color for _, color in JET_STOPS], dtype=np.float32)
    rgb = np.empty(heat.shape + (3,), dtype=np.float32)
    for channel in range(3):
        rgb[..., channel] = np.interp(heat, stops, colors[:, channel])
    return rgb.astype(np.uint8)


def overlay_image(view, heat):
    """Alpha-смешивание кадра с цветной тепловой картой."""
    pixels = np.asarray(view, dtype=np.float32)
    colored = jet(heat).astype(np.float32)
    blended = (1.0 - OVERLAY_ALPHA) * pixels + OVERLAY_ALPHA * colored
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8), "RGB")


def png_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def explain(payload, weights=WEIGHTS, digest=WEIGHTS_SHA256, size=WEIGHTS_SIZE,
            dataset_dir=DATASET_DIR, model=None, device=None):
    example, method, target, steps = validate(payload)
    view = load_view(example, dataset_dir)
    if model is None:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(weights, digest, size, device)
    else:
        model = model.eval()
        device = next(model.parameters()).device
    raw = transforms.functional.to_tensor(view).unsqueeze(0).to(device)
    x = transforms.functional.normalize(raw, MEAN, STD)
    with torch.no_grad():
        logits = model(x)
        probabilities = F.softmax(logits, dim=1)[0]
        values, indices = torch.topk(probabilities, TOP_K)
    top = [(int(index), float(value)) for value, index in zip(values.tolist(), indices.tolist())]
    if target is None:
        target = top[0][0]
    convergence = None
    with torch.enable_grad():
        if method == "saliency":
            heat = grayscale_heat(pixel_magnitude(input_gradient(model, x, target)[0]))
        elif method == "smoothgrad":
            heat = grayscale_heat(pixel_magnitude(smoothgrad_attribution(model, raw, target, steps)))
        elif method == "ig":
            attribution, residual = integrated_gradients(model, raw, x, target, steps)
            heat = grayscale_heat(pixel_magnitude(attribution))
            convergence = round(float(residual), 6)
        elif method == "cam":
            heat = activation_heat(class_activation(model, x, target, plusplus=False))
        elif method == "campp":
            heat = activation_heat(class_activation(model, x, target, plusplus=True))
        else:  # pragma: no cover - method уже проверен в validate()
            raise RequestError("Неизвестный метод объяснения.")
    return {
        "original": png_data_url(view),
        "overlay": png_data_url(overlay_image(view, heat)),
        "targets": [
            {"id": index, "label": CATEGORIES[index], "probability": round(probability, 6)}
            for index, probability in top
        ],
        "target": int(target),
        "convergence": convergence,
    }


def main():
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf8"))
        result = explain(payload)
    except RequestError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, MemoryError) as exc:
        # Непредвиденная ошибка: ненулевой код и короткая строка в stderr.
        print(f"explainability_vision_worker: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
