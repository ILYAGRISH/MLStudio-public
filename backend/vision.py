"""Статистика компактных сетей L08 без загрузки PyTorch в FastAPI."""
from pathlib import Path
from typing import Literal, get_args

Family = Literal["vgg", "inception", "resnet", "resnext"]
Width = Literal[16, 32, 64]
WIDTHS = get_args(Width)
MODEL_SOURCE = Path(__file__).with_name("vision_models.py")
BLOCKS = {
    "vgg": ("VGG", "Две свёртки 3×3 подряд. Каждая сохраняет ширину карты и число каналов."),
    "inception": ("Inception", "Четыре ветви обрабатывают один вход. Их выходы объединяются по оси каналов."),
    "resnet": ("ResNet", "После двух свёрток прибавляем исходный вход, затем применяем ReLU. Размеры совпадают."),
    "resnext": ("ResNeXt", "В обеих свёртках по четыре группы каналов. Как в ResNet, прибавляем вход перед ReLU."),
}


def summary(family: Family, width: Width):
    title, explanation = BLOCKS[family]
    c = width
    layers = []

    def layer(name, shape, params, macs, description):
        layers.append(dict(name=name, shape=shape, params=params, macs=macs, description=description))

    def block(index, side):
        # Одинаковые веса применяются во всех позициях выходной карты.
        if family == "inception":
            branch = c // 4
            weights = 4*c*branch + (9 + 25)*branch**2
            bn_params = 6 * 2 * branch
        else:
            groups = 4 if family == "resnext" else 1
            weights = 2 * 9 * (c // groups) * c
            bn_params = 2 * 2 * c
        layer(f"{title} · блок {index}", f"{c}×{side}×{side}", weights + bn_params,
              weights * side**2, explanation)

    layer("Входная свёртка", f"{c}×28×28", 9*c + 2*c, 9*c*28**2,
          f"Из одного канала получаем {c} карт признаков. После свёртки 3×3 идут BatchNorm и ReLU.")
    block(1, 28)
    layer("Max Pooling", f"{c}×14×14", 0, 0, "Максимум в каждом окне 2×2. Шаг 2 уменьшает обе стороны вдвое.")
    block(2, 14)
    layer("Global Average Pooling", f"{c}×1×1", 0, 0,
          "Усредняем 196 значений внутри каждой карты. На канал остаётся одно число.")
    layer("Классификатор", "10", (c+1)*10, c*10,
          f"По {c} признакам линейный слой вычисляет десять оценок классов. У каждой есть своё смещение.")
    return dict(family=family, width=width, layers=layers,
                params=sum(row["params"] for row in layers), macs=sum(row["macs"] for row in layers))


def compare(width: Width):
    source = MODEL_SOURCE.read_text(encoding="utf-8")
    results = []
    for family in BLOCKS:
        result = summary(family, width)
        result["code"] = source + f'''

# Один пример MNIST. Проверяем размер выхода и число обучаемых параметров.
import torch
model = VisionNet({family!r}, {width}).eval()
with torch.no_grad():
    print("Форма выхода:", model(torch.zeros(1, 784)).shape)
print("Параметры:", sum(p.numel() for p in model.parameters() if p.requires_grad))
'''
        results.append(result)
    return results
