"""ML Studio · L11. Mask R-CNN ResNet-50 FPN, веса COCO_V1 из torchvision."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models.detection import MaskRCNN, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms.functional import to_tensor

RAW = Path("storage/datasets/coco11/raw")
TARGETS = {448263: 1, 60855: 53, 435206: 21}
LABELS = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]


def read_photo(source):
    with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as image:
        if image.width * image.height > 24_000_000 or getattr(image, "is_animated", False):
            raise ValueError("Нужна фотография до 24 Мп без анимации.")
        image = ImageOps.exif_transpose(image)
        image.thumbnail((960, 960), Image.Resampling.LANCZOS)
        if min(image.size) < 16:
            raise ValueError("Слишком узкое изображение: после масштабирования нужно хотя бы 16 пикселей.")
        return image.convert("RGB")


def load_model(weights, digest, device):
    # Повторяем конфигурацию torchvision COCO_V1, без загрузок из сети.
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Повреждён файл весов Mask R-CNN.")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None)
    model = MaskRCNN(backbone, num_classes=len(LABELS), box_detections_per_img=20)
    model.load_state_dict(state)
    for layer in model.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, image, device):
    result = model([to_tensor(image).to(device)])[0]
    for score, label, box, mask in zip(*(result[k].cpu() for k in ("scores", "labels", "boxes", "masks"))):
        if float(score) < .10:
            continue
        # В читалке храним вероятности как 8-битные PNG. Порог меняется без пересчёта сети.
        pixels = (255 * mask[0]).round().byte().numpy()
        yield int(label), float(score), box.tolist(), pixels


def reference(sample, size):
    """Объединяем экземпляры одного класса без iscrowd, как в ячейке 60 L11."""
    from pycocotools import mask

    width, height = size
    annotations = json.loads((RAW / "instances_val2017.json").read_bytes())["annotations"]
    target = TARGETS[sample]
    truth = np.zeros((height, width), dtype=bool)
    count = 0
    for item in annotations:
        if item["image_id"] == sample and item["category_id"] == target and not item["iscrowd"]:
            rles = mask.frPyObjects(item["segmentation"], height, width)
            truth |= mask.decode(mask.merge(rles)).astype(bool)
            count += 1
    if not count:
        raise ValueError("В файле COCO нет эталонных масок.")
    return target, count, truth


def demo(source, sample, weights, digest, score_min, threshold):
    image = read_photo(source)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(weights, digest, device)
    union = np.zeros((image.height, image.width), dtype=bool)
    for index, (label, score, box, pixels) in enumerate(predict(model, image, device), 1):
        if score < score_min:
            continue
        selected = pixels / 255 >= threshold
        print(index, LABELS[label], round(score, 4), "XYXY:", box, "площадь:", selected.sum())
        Image.fromarray(selected).save(f"mask_{index}_{label}.png")
        if TARGETS.get(sample) == label:
            union |= selected
    if sample:
        target, count, truth = reference(sample, image.size)
        intersection = (truth & union).sum()
        print(LABELS[target], "экземпляров в COCO:", count, "IoU:", intersection / (truth | union).sum(),
              "Dice:", 2 * intersection / (truth.sum() + union.sum()))
