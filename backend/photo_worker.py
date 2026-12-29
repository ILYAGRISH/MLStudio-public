"""Один процесс .venv-nn на снимок. Содержимое загрузок остаётся в памяти."""
import base64
import json
import sys
from io import BytesIO

import torch
from PIL import Image

from tools.download_coco11 import WEIGHTS, WEIGHTS_SHA256
from .photo_model import LABELS, RAW, load_model, predict, read_photo, reference

NAMES = dict(zip((name for name in LABELS[1:] if name != "N/A"), (
    "человек|велосипед|автомобиль|мотоцикл|самолёт|автобус|поезд|грузовик|лодка|светофор|"
    "гидрант|знак «Стоп»|паркомат|скамейка|птица|кошка|собака|лошадь|овца|корова|"
    "слон|медведь|зебра|жираф|рюкзак|зонт|сумка|галстук|чемодан|фрисби|лыжи|сноуборд|"
    "мяч|воздушный змей|бейсбольная бита|бейсбольная перчатка|скейтборд|доска для сёрфинга|"
    "теннисная ракетка|бутылка|бокал|чашка|вилка|нож|ложка|миска|банан|яблоко|бутерброд|"
    "апельсин|брокколи|морковь|хот-дог|пицца|пончик|торт|стул|диван|растение в горшке|"
    "кровать|обеденный стол|унитаз|телевизор|ноутбук|мышь|пульт|клавиатура|телефон|"
    "микроволновая печь|духовка|тостер|раковина|холодильник|книга|часы|ваза|ножницы|"
    "плюшевый медведь|фен|зубная щётка"
).split("|"), strict=True))


def png(image):
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def segment(label, pixels, **attrs):
    return dict(category=label, label=LABELS[label], name=NAMES[LABELS[label]],
                mask=png(Image.fromarray(pixels)), **attrs)


def analyze(sample):
    try:
        source = RAW / f"{sample:012}.jpg" if sample else BytesIO(sys.stdin.buffer.read())
        image = read_photo(source)
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        return {"error": str(exc) if isinstance(exc, ValueError) else
                "Не удалось прочитать фото. Нужен JPEG, PNG или WebP до 24 Мп."}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(WEIGHTS, WEIGHTS_SHA256, device)
    objects = [segment(label, mask, score=score, box=box)
               for label, score, box, mask in predict(model, image, device)]
    truth = None
    if sample:
        category, count, mask = reference(sample, image.size)
        truth = segment(category, mask.astype("uint8") * 255, count=count)
    image.info.clear()
    return dict(width=image.width, height=image.height, device=device.upper(),
                image=png(image), objects=objects, reference=truth)


if __name__ == "__main__":
    print(json.dumps(analyze(int(sys.argv[1])), ensure_ascii=False))
