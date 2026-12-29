"""Экспорт учебного скрипта обучения MNIST для L05–L08.

Модуль не импортирует torch: он только собирает текст самостоятельного
скрипта, который повторяет расчёт backend/mnist_worker.py на чистой модели.
"""
import inspect
from string import Template

from . import mnist_study
from .vision import BLOCKS, MODEL_SOURCE, WIDTHS

FIELDS = ("epochs", "hidden", "rate", "batch", "seed", "device", "limit")

TEMPLATE = Template('''r"""Обучение $TITLE на MNIST — тот же расчёт, что в ML Studio ($LECTURE).

Запуск из корня проекта: .venv-nn\\Scripts\\python.exe -X utf8 $FILENAME
Данные: storage/datasets/mnist/raw или MLSTUDIO_MNIST_DIR. Читаются только
train-файлы, тест не используется; контрольные точки не создаются.
"""
import gzip, os, struct
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# HIDDEN — число каналов для VisionNet или нейронов скрытого слоя для MLP.
EPOCHS, HIDDEN, RATE = $EPOCHS, $HIDDEN, $RATE
BATCH, SEED, LIMIT = $BATCH, $SEED, $LIMIT
DEVICE = $DEVICE
SPLIT_SEED = 42
MEAN, STD = 0.1307, 0.3081
RAW = Path(os.environ.get("MLSTUDIO_MNIST_DIR") or "storage/datasets/mnist/raw")
def read_images():
    # idx-файл изображений MNIST: заголовок 16 байт, затем 28×28 байт.
    data = gzip.open(RAW / "train-images-idx3-ubyte.gz", "rb").read()
    count = struct.unpack(">I", data[4:8])[0]
    return np.frombuffer(data[16:], dtype=np.uint8).reshape(count, 28, 28).copy()
def read_labels():
    # idx-файл меток MNIST: заголовок 8 байт, затем классы 0..9.
    data = gzip.open(RAW / "train-labels-idx1-ubyte.gz", "rb").read()
    return np.frombuffer(data[8:], dtype=np.uint8).astype(np.int64)
def prepare(images, labels):
    # Фиксированное разбиение: 50k обучение и 10k валидация (малые наборы 5:1).
    validation = 10_000 if len(images) >= 60_000 else max(1, len(images) // 6)
    train_pool = len(images) - validation
    if LIMIT > train_pool:
        raise SystemExit(f"limit={LIMIT} больше доступных {train_pool} примеров.")
    order = np.random.default_rng(SPLIT_SEED).permutation(len(images))
    train_index = order[:train_pool][:LIMIT]
    val_index = order[train_pool:train_pool + validation]
    def norm(index):
        values = torch.from_numpy(np.ascontiguousarray(images[index]).reshape(len(index), -1)).float()
        return values.div_(255.0).sub_(MEAN).div_(STD)  # нормировка обучения
    return (norm(train_index), torch.from_numpy(np.ascontiguousarray(labels[train_index])).long(),
            norm(val_index), torch.from_numpy(np.ascontiguousarray(labels[val_index])).long())

$HELPERS

def train_epoch(model, optimizer, x, y, device, epoch):
    # Одна эпоха: перемешивание, мини-пакеты, CrossEntropy и шаг SGD.
    model.train()
    generator = torch.Generator()
    generator.manual_seed((SEED * 1_000_003 + epoch) % (2 ** 63 - 1))
    order = torch.randperm(len(y), generator=generator)
    total_loss, correct = 0.0, 0
    for index in batch_indices(order, BATCH, $BN):
        xb, yb = x[index].to(device), y[index].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)  # среднее по мини-пакету
        total_loss += loss.item() * len(yb)
        correct += int((logits.argmax(1) == yb).sum().item())
        loss.backward()
        optimizer.step()
    return total_loss / len(y), correct / len(y)
def evaluate(model, x, y, device):
    # Валидация без обновления весов, пакетами по 2000.
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(y), 2000):
            xb, yb = x[start:start + 2000].to(device), y[start:start + 2000].to(device)
            logits = model(xb)
            total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
            correct += int((logits.argmax(1) == yb).sum().item())
    return total_loss / len(y), correct / len(y)
def main():
    # Чистая модель: seed, устройство, train-данные, обучение и метрики.
    torch.manual_seed(SEED % (2 ** 63 - 1))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED % (2 ** 63 - 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if DEVICE == "cuda" and not torch.cuda.is_available(): raise SystemExit('CUDA недоступна. Укажите device "cpu" или "auto".')
    device = torch.device("cuda" if DEVICE == "auto" and torch.cuda.is_available() else "cpu" if DEVICE == "auto" else DEVICE)
    if not RAW.is_dir(): raise SystemExit(f"Нет папки с MNIST: {RAW}. Запустите скрипт из корня проекта.")
    images, labels = read_images(), read_labels()
    train_x, train_y, val_x, val_y = prepare(images, labels)
    $SETUP
    for epoch in range(1, EPOCHS + 1):
        $EPOCH
        train_loss, train_accuracy = train_epoch(model, optimizer, train_x, train_y, device, epoch)
        val_loss, val_accuracy = evaluate(model, val_x, val_y, device)
        print(f"Эпоха {epoch}: обучение loss={train_loss!r}, accuracy={train_accuracy!r}; "
               f"валидация loss={val_loss!r}, accuracy={val_accuracy!r}")
        $STOP
if __name__ == "__main__": main()
''')


CNN_TEMPLATE = Template('''r"""Учебное обучение CNN (адаптированная LeNet) на MNIST — тот же расчёт, что в ML Studio (L06).

Запуск из корня проекта: .venv-nn\\Scripts\\python.exe -X utf8 mnist_cnn_training.py
Данные: storage/datasets/mnist/raw или MLSTUDIO_MNIST_DIR. Читаются только
train-файлы, тест не используется; контрольные точки не создаются.
Архитектура: 1×28×28 → Conv(1→8, 3×3) → ReLU → MaxPool(2) → Conv(8→16, 3×3)
→ ReLU → MaxPool(2) → Flatten → Linear(400→HIDDEN) → ReLU → Linear(HIDDEN→10).
"""
import gzip, os, struct
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Настройки запуска: эпохи, скрытый слой, скорость обучения, пакет, seed, лимит.
EPOCHS, HIDDEN, RATE = $EPOCHS, $HIDDEN, $RATE
BATCH, SEED, LIMIT = $BATCH, $SEED, $LIMIT
DEVICE = $DEVICE
SPLIT_SEED = 42
MEAN, STD = 0.1307, 0.3081
RAW = Path(os.environ.get("MLSTUDIO_MNIST_DIR") or "storage/datasets/mnist/raw")
def read_images():
    # idx-файл изображений MNIST: заголовок 16 байт, затем 28×28 байт.
    data = gzip.open(RAW / "train-images-idx3-ubyte.gz", "rb").read()
    count = struct.unpack(">I", data[4:8])[0]
    return np.frombuffer(data[16:], dtype=np.uint8).reshape(count, 28, 28).copy()
def read_labels():
    # idx-файл меток MNIST: заголовок 8 байт, затем классы 0..9.
    data = gzip.open(RAW / "train-labels-idx1-ubyte.gz", "rb").read()
    return np.frombuffer(data[8:], dtype=np.uint8).astype(np.int64)
def prepare(images, labels):
    # Фиксированное разбиение: 50k обучение и 10k валидация (малые наборы 5:1).
    validation = 10_000 if len(images) >= 60_000 else max(1, len(images) // 6)
    train_pool = len(images) - validation
    if LIMIT > train_pool:
        raise SystemExit(f"limit={LIMIT} больше доступных {train_pool} примеров.")
    order = np.random.default_rng(SPLIT_SEED).permutation(len(images))
    train_index = order[:train_pool][:LIMIT]
    val_index = order[train_pool:train_pool + validation]
    def norm(index):
        values = torch.from_numpy(np.ascontiguousarray(images[index]).reshape(len(index), -1)).float()
        return values.div_(255.0).sub_(MEAN).div_(STD)  # нормировка обучения
    return (norm(train_index), torch.from_numpy(np.ascontiguousarray(labels[train_index])).long(),
            norm(val_index), torch.from_numpy(np.ascontiguousarray(labels[val_index])).long())
class CNN(nn.Module):
    # Адаптированная LeNet для плоского входа 784: свёртки 3×3 без padding.
    def __init__(self, hidden):
        super().__init__()
        self.features = nn.Sequential(
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, 8, 3),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 10),
        )
    def forward(self, x):
        return self.classifier(self.features(x))
def train_epoch(model, optimizer, x, y, device, epoch):
    # Одна эпоха: перемешивание, мини-пакеты, CrossEntropy и шаг SGD.
    model.train()
    generator = torch.Generator()
    generator.manual_seed((SEED * 1_000_003 + epoch) % (2 ** 63 - 1))
    order = torch.randperm(len(y), generator=generator)
    total_loss, correct = 0.0, 0
    for start in range(0, len(y), BATCH):
        index = order[start:start + BATCH]
        xb, yb = x[index].to(device), y[index].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)  # среднее по мини-пакету
        total_loss += loss.item() * len(yb)
        correct += int((logits.argmax(1) == yb).sum().item())
        loss.backward()
        optimizer.step()
    return total_loss / len(y), correct / len(y)
def evaluate(model, x, y, device):
    # Валидация без обновления весов, пакетами по 2000.
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(y), 2000):
            xb, yb = x[start:start + 2000].to(device), y[start:start + 2000].to(device)
            logits = model(xb)
            total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
            correct += int((logits.argmax(1) == yb).sum().item())
    return total_loss / len(y), correct / len(y)
def main():
    # Чистая модель: seed, устройство, train-данные, обучение и метрики.
    torch.manual_seed(SEED % (2 ** 63 - 1))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED % (2 ** 63 - 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if DEVICE == "cuda" and not torch.cuda.is_available(): raise SystemExit('CUDA недоступна. Укажите device "cpu" или "auto".')
    device = torch.device("cuda" if DEVICE == "auto" and torch.cuda.is_available() else "cpu" if DEVICE == "auto" else DEVICE)
    if not RAW.is_dir(): raise SystemExit(f"Нет папки с MNIST: {RAW}. Запустите скрипт из корня проекта.")
    images, labels = read_images(), read_labels()
    train_x, train_y, val_x, val_y = prepare(images, labels)
    model = CNN(HIDDEN).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=RATE)
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_epoch(model, optimizer, train_x, train_y, device, epoch)
        val_loss, val_accuracy = evaluate(model, val_x, val_y, device)
        print(f"Эпоха {epoch}: обучение loss={train_loss!r}, accuracy={train_accuracy!r}; "
              f"валидация loss={val_loss!r}, accuracy={val_accuracy!r}")
if __name__ == "__main__": main()
''')


def training_script(config: dict) -> str:
    """Возвращает самостоятельный скрипт для выбранной конфигурации."""
    if hasattr(config, "model_dump"):
        config = config.model_dump()
    missing = [name for name in FIELDS if name not in config]
    if missing:
        raise ValueError("В конфигурации нет полей: " + ", ".join(missing) + ".")
    architecture = config.get("architecture", "mlp")
    if architecture not in ("mlp", "cnn", "study", "vision"):
        raise ValueError("Неизвестная архитектура модели.")
    study = architecture == "study"
    vision = architecture == "vision"
    family = None
    if vision:
        family = config.get("family")
        if not isinstance(family, str) or family.strip().lower() not in BLOCKS:
            raise ValueError("Для vision укажите family: vgg, resnet, resnext или inception.")
        family = family.strip().lower()
        if int(config["hidden"]) not in WIDTHS:
            raise ValueError("Для vision поле hidden должно быть 16, 32 или 64.")
    template = CNN_TEMPLATE if architecture == "cnn" else TEMPLATE
    helpers = inspect.getsource(mnist_study.batch_indices)
    if vision:
        helpers = MODEL_SOURCE.read_text(encoding="utf8") + "\n" + helpers
    if study:
        helpers = (inspect.getsource(mnist_study) + f"\ncfg = {config!r}\n"
                   "cfg.update(hidden=HIDDEN, rate=RATE, seed=SEED)")
    if vision:
        setup = (f"model = VisionNet({family!r}, HIDDEN).to(device)\n"
                 "    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)")
    elif study:
        setup = ("model = study_model(cfg).to(device)\n    optimizer = study_optimizer(model, cfg)\n"
                 "    history = []")
    else:
        setup = ("model = nn.Sequential(nn.Flatten(), nn.Linear(784, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 10)).to(device)\n"
                 "    optimizer = torch.optim.SGD(model.parameters(), lr=RATE)")
    return template.substitute(
        TITLE="VisionNet" if vision else "MLP",
        LECTURE="L08" if vision else "L07" if study else "L05",
        FILENAME=("mnist_vision_training.py" if vision else
                  "mnist_study_training.py" if study else "mnist_training.py"),
        HELPERS=helpers,
        BN='cfg["batchnorm"]' if study else "False",
        SETUP=setup,
        EPOCH="print('lr:', start_epoch(cfg, optimizer, epoch))" if study else "",
        STOP=('history.append(dict(val_loss=val_loss))\n        if early_stop(history, cfg["patience"]):\n'
              '            print("Ранняя остановка")\n            break' if study else ""),
        EPOCHS=int(config["epochs"]),
        HIDDEN=int(config["hidden"]),
        RATE=repr(float(config["rate"])),
        BATCH=int(config["batch"]),
        SEED=int(config["seed"]),
        DEVICE=repr(str(config["device"])),
        LIMIT=int(config["limit"]),
    )
